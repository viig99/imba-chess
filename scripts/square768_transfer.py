"""Matched search distillation on the frozen December replay, excluding engine rows."""
import json
from pathlib import Path
import random

import torch

from imba_chess.config import load_repo_config
from imba_chess.data.move_vocab import MoveVocab
from imba_chess.model import build_chess_model, build_hstu_chess_config, create_batch_block_mask
from imba_chess.model.checkpoint import load_initial_weights

ROOT = Path("artifacts/square768")


def packs(data, split, limit=2048):
    rows = data["rows"]
    offsets = data["offsets"].long()
    games = torch.unique(rows["game"][rows["split"] == split]).long()
    bounds = torch.searchsorted(rows["game"].long(), torch.arange(len(offsets)))
    result = []
    starts, indices, samples = [0], [], []
    for game in games.tolist():
        lo, hi = offsets[game:game+2].tolist()
        if starts[-1] and starts[-1] + hi-lo > limit:
            result.append((starts, torch.cat(indices), torch.cat(samples)))
            starts, indices, samples = [0], [], []
        starts.append(starts[-1]+hi-lo)
        indices.append(torch.arange(lo, hi))
        samples.append(torch.arange(bounds[game], bounds[game+1]))
    if samples:
        result.append((starts, torch.cat(indices), torch.cat(samples)))
    ids = torch.cat([item[2] for item in result])
    assert torch.equal(ids, torch.where(rows["split"] == split)[0])
    return result


def predict(model, data, pack):
    offsets, tokens, ids = pack
    rows = data["rows"]
    batch = {k: v[tokens].cuda().long() for k, v in data["inputs"].items()}
    batch.update(seq_offsets=torch.tensor(offsets, device="cuda"), total_tokens=len(tokens))
    mask = create_batch_block_mask(batch["seq_offsets"], total_tokens=len(tokens), device=torch.device("cuda"))
    pos = torch.searchsorted(tokens, rows["idx"][ids].long())
    assert torch.equal(tokens[pos], rows["idx"][ids].long())
    legal = rows["legal"][ids].cuda().long()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(batch, block_mask=mask, return_loss=False)["logits"]
    return logits[pos.cuda()].gather(1, legal).float().masked_fill(legal == 0, -1e9).log_softmax(1)


def compare(target, before, after):
    best = target.argmax(1)
    old, new = before.argmax(1), after.argmax(1)
    right, now = old == best, new == best
    def kl(pred):
        return (target * (target.clamp_min(1e-20).log() - pred)).sum(1).mean().item()
    return dict(rows=len(best), before_kl=kl(before), after_kl=kl(after),
                before_correct=int(right.sum()), after_correct=int(now.sum()),
                fixes=int((~right & now).sum()), breaks=int((right & ~now).sum()))


def main():
    torch.set_num_threads(1)
    data = torch.load("artifacts/transfer-2026-12-11/data.pt", mmap=True, map_location="cpu")
    assert data["splits"][1:3] == ["train", "held"]
    train, held = packs(data, 1), packs(data, 2)
    random.Random(73).shuffle(train)
    target = data["rows"]["policy"][data["rows"]["split"] == 2]
    results = {}
    for name, config, path in [
        ("v4", "v4", Path("artifacts/checkpoints_keep/flatten53250_supervised_last_checkpoint.pt")),
        ("square", "square768", Path("artifacts/checkpoints_square768/matched.pt")),
        ("square_rl", "square768_aux3", ROOT / "rl/actor-000016.pt"),
    ]:
        cfg = load_repo_config(f"config/imba_chess_{config}.toml")
        vocab = MoveVocab.load(cfg.vocab.path)
        model = build_chess_model(build_hstu_chess_config(cfg.model, move_vocab_size=len(vocab)), vocab=vocab)
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        load_initial_weights(model, state["ema_model"] if name == "square_rl" else state)
        model.cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True)
        with torch.no_grad():
            before = torch.cat([predict(model.eval(), data, p).cpu() for p in held])
        model.train()
        for pack in train:
            optimizer.zero_grad(set_to_none=True)
            pred = predict(model, data, pack)
            loss = -(pred * data["rows"]["policy"][pack[2]].cuda()).sum(1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        with torch.no_grad():
            after = torch.cat([predict(model.eval(), data, p).cpu() for p in held])
        results[name] = compare(target, before, after)
        print(name, results[name], flush=True)
        (ROOT / "transfer.json").write_text(json.dumps(results, indent=2)+"\n")
        del model, optimizer, state


if __name__ == "__main__":
    main()
