"""CPU-only snapshots of V2 geometry, with full-game validation ablations."""
from dataclasses import replace
from pathlib import Path
import argparse
import json
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

import train
from imba_chess.config import load_repo_config
from imba_chess.data.move_vocab import MoveVocab
from imba_chess.model import build_chess_model, build_hstu_chess_config
from imba_chess.model.checkpoint import load_initial_weights

ROOT = Path("artifacts/checkpoints_square768_v2")
OUT = ROOT / "bias"
CFG = load_repo_config("config/imba_chess_square768_v2.toml")
r, f = torch.meshgrid(torch.arange(-7, 8), torch.arange(-7, 8), indexing="ij")
weights = (8 - r.abs()) * (8 - f.abs())
assert weights.sum() == 4096
near_diag = (r.abs() == 1) & (f.abs() == 1)
groups = {
    "adjacent_diagonal": near_diag,
    "adjacent_straight": r.abs() + f.abs() == 1,
    "knight": r.square() + f.square() == 5,
    "long_diagonal": (r.abs() == f.abs()) & (r.abs() >= 2),
    "long_straight": (r * f == 0) & (r.abs() + f.abs() >= 2),
    "self": (r == 0) & (f == 0),
}


def center(tables):
    # Center by number of realizable ordered pairs at each offset.
    return tables - (tables * weights).sum((-1, -2), keepdim=True) / 4096


def draw(tables, step):
    im = Image.new("RGB", (1050, 820), "#fafafa")
    pen = ImageDraw.Draw(im)
    def label(x, y, msg, size=16, color="#17273a"):
        pen.text((x, y), msg, font=ImageFont.load_default(size=size), fill=color)
    label(26, 15, f"Square768 V2    /    Learned attention bias    /    Step {step:,}", 25)
    label(26, 54, "Key relative to query     |     File increases right, rank increases up     |     Outlined cell = same square")
    limit = max(.5, round(float(tables.abs().max()) + .05, 1))
    for i, table in enumerate(tables.flatten(0, 1)):
        x, y = 49 + 340*(i % 3), 121 + (i // 3)*345
        label(x, y-32, f"Layer {i//2+1}    Head {i%2+1}", 19)
        for row in range(15):
            for col in range(15):
                t = float(table[14-row, col])/limit
                end = (189,52,19) if t > 0 else (24,82,172)
                rgb = tuple(round(245+(c-245)*abs(t)) for c in end)
                a,b = x+19*col, y+19*row
                pen.rectangle((a,b,a+17,b+17), fill=rgb, outline="#15232c" if col==row==7 else None)
        for j in (0, 7, 14):
            label(x+19*j+1, y+285, str(j-7), 13)
            label(x-21, y+19*j, str(7-j), 13)
    label(35, 780, f"Blue   -{limit:.1f}", 17, "#1852ac")
    label(177, 780, "White   0", 17)
    label(315, 780, f"Orange   +{limit:.1f}", 17, "#bd3413")
    label(505, 780, "Centered attention logits, before content and softmax", 16)
    return im


def ablations(model, batches, params):
    reference = []
    result = {}
    original = [p.clone() for p in params]
    for name in ["intact", "all", "adjacent_diagonal", "adjacent_straight", "knight",
                 *[f"L{i+1}H{j+1}" for i in range(3) for j in range(2)]]:
        for layer, (p, raw) in enumerate(zip(params, original)):
            p.copy_(raw)
            if name == "all":
                p.zero_()
            elif name in groups:
                p[:, groups[name]] = (raw-center(raw))[:, 0, 0, None]
            elif name.startswith(f"L{layer+1}H"):
                p[int(name[-1])-1].zero_()
        values = []
        for i, batch in enumerate(batches):
            out = model(batch, return_loss=False)
            target = batch["target_move_id"]
            valid = target != -100
            logits = out["logits"][valid].float()
            top = logits.argmax(1)
            val = out["value_logits"][valid].float().softmax(1)
            if name == "intact":
                reference.append((top, val))
            values.append(torch.stack((F.cross_entropy(logits, target[valid], reduction="none"),
                                       (top == target[valid]).float(), (top != reference[i][0]).float(),
                                       (val-reference[i][1]).abs().sum(1)/2), 1))
        all_rows = torch.cat(values)
        result[name] = dict(zip(("ce", "accuracy", "switch_rate", "wdl_total_variation"),
                                all_rows.mean(0).tolist()))
        result[name]["delta_ce"] = result[name]["ce"] - result["intact"]["ce"]
        result[name]["positions"] = len(all_rows)
    return result


@torch.inference_mode()
def inspect(path, step):
    ckpt = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
    assert ckpt.get("iteration", ckpt.get("trainer", {}).get("iteration")) == step
    vocab = MoveVocab.load(CFG.vocab.path)
    model = build_chess_model(build_hstu_chess_config(CFG.model, move_vocab_size=len(vocab)), vocab=vocab).eval()
    load_initial_weights(model, ckpt)
    params = [b.relative_bias.table for b in model.board_encoder.blocks]
    raw = torch.stack(params)
    tables = center(raw)
    im = draw(tables, step)
    im.save(OUT / f"{step}.png")
    cfg = train._make_eval_runtime_config(CFG, val_max_games=64)
    cfg = replace(cfg, dataloader=replace(cfg.dataloader, max_tokens_per_batch=512))
    batches = list(train.build_event_dataloader(lichess_dataset=train._make_dataset(cfg,split="val"),
                                                config=cfg, move_vocab=vocab))
    assert sum(int(b["num_games"]) for b in batches) == 64
    result = dict(step=step, games=64, tables=raw.tolist(), groups={}, effects=ablations(model,batches,params))
    for name, mask in groups.items():
        result["groups"][name] = ((tables * weights * mask).sum((-1,-2))/(weights*mask).sum()).tolist()
    with SummaryWriter(str(OUT/"tb")) as tb:
        tb.add_image("geometry/six_heads", np.array(im), step, dataformats="HWC")
        for name, stats in result["effects"].items():
            tb.add_scalar("delta_ce/"+name, stats["delta_ce"], step)
            tb.add_scalar("switch_rate/"+name, stats["switch_rate"], step)
    temp = OUT / f"{step}.tmp"
    temp.write_text(json.dumps(result, indent=2)+"\n")
    temp.replace(OUT/f"{step}.json")
    print(step, result["effects"]["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--early", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    if args.early:
        inspect(OUT/"early.pt", 2000)
    else:
        for epoch in (1, 2):
            step = epoch * CFG.training.steps_per_epoch
            if (OUT/f"{step}.json").exists():
                continue
            while True:
                state = json.loads((ROOT/"plateau.json").read_text())
                paths = list(ROOT.glob(f"best_hr10_checkpoint_{epoch}_hr10=*.pt"))
                if state["iteration"] >= step:
                    if not paths:
                        raise FileNotFoundError(f"Missing full validation checkpoint for epoch {epoch}")
                    inspect(paths[0], step)
                    break
                if state["stopped"]:
                    raise RuntimeError("Training ended before the requested validation")
                time.sleep(45)
