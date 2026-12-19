"""Compare V2 policy objectives on matched replay and independent Stockfish move scores."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from collections import defaultdict

import chess
import numpy as np

import torch
from imba_chess.config import load_repo_config
from imba_chess.data.board_state import BoardStateEncoder
from imba_chess.data.move_vocab import MoveVocab
from imba_chess.data.self_play_store import SelfPlayStore, atomic_json
from imba_chess.model import build_chess_model, build_hstu_chess_config, create_batch_dense_mask
from imba_chess.self_play.config import load_config
from imba_chess.self_play.trainer import Stage2Trainer
from imba_chess.eval.golden import read_labels, validate_labels
from imba_chess.eval.position_evaluator import _SequenceHistory
from square768_transfer import packs


OUT = Path("artifacts/preference-v1")
CFG = load_config("config/self_play_preference_v1.toml")
GOLD = Path("artifacts/eval/golden-v1-2026-10-18")


def bootstrap(group, values):
    keys, ix = np.unique(group, return_inverse=True)
    counts = np.bincount(ix)
    sums = np.bincount(ix, weights=values)
    rng = np.random.default_rng(94)
    draws = rng.integers(len(keys), size=(4000, len(keys)))
    means = sums[draws].sum(1) / counts[draws].sum(1)
    return [round(float(x),6) for x in (np.mean(values), *np.quantile(means,[.025,.975]))]


def golden_data(vocab, encoder):
    """Group all labelled test plies by game so history and bootstrap units agree."""
    manifest = json.loads((GOLD / "positions.json").read_text())
    labels = read_labels(GOLD / "reference-200k/labels.jsonl")
    validate_labels(manifest, labels)
    games = defaultdict(dict)
    for pos in manifest["positions"]:
        if pos["split"] == "test":
            games[pos["game_id"]][len(pos["prefix_moves"])] = pos
    inputs, offsets = defaultdict(list), [0]
    rows = defaultdict(list)
    for j, positions in enumerate(games.values()):
        history = _SequenceHistory(move_vocab=vocab, board_state_encoder=encoder)
        board = chess.Board()
        for ply, move in enumerate(positions[max(positions)]["prefix_moves"] + [None]):
            history.append_observed_position(board)
            if ply in positions:
                pos = positions[ply]
                ref = labels[pos["position_id"]]
                if pos["fen"] != board.fen() or set(ref["moves"]) != {m.uci() for m in board.legal_moves}:
                    raise ValueError("Mismatched reference position")
                rows["idx"].append(offsets[-1] + ply + 1)
                rows["game"].append(j)
                rows["legal"].append([vocab.encode(m) for m in ref["moves"]])
                rows["q"].append([2*m["expectation"]-1 for m in ref["moves"].values()])
                rows["wdl"].append(ref["root"]["wdl"])
            if move is not None:
                history.record_played_move(move)
                board.push_uci(move)
        offsets.append(offsets[-1] + len(history.seq_token_id))
        batch = history._build_single_batch()
        for k in ("piece_ids", "seq_token_id", "turn_id", "castle_id", "ep_file_id",
                  "halfmove_bucket_id", "fullmove_bucket_id", "prev_move_id"):
            inputs[k].append(batch[k])
    width = max(map(len, rows["legal"]))
    rows["visits"] = [[1]*len(row) for row in rows["legal"]]
    for k in ("visits", "legal", "q"):
        rows[k] = [r + [0]*(width-len(r)) for r in rows[k]]
    rows["split"] = [3]*len(rows["game"])
    return dict(inputs={k:torch.cat(v) for k,v in inputs.items()}, offsets=torch.tensor(offsets),
                rows={k:torch.tensor(v) for k,v in rows.items()})


@torch.no_grad()
def predict(model, data):
    model.eval()
    rows = data["rows"]
    logs, values = [], []
    for offsets, tokens, ids in packs(data, 3, limit=1024):
        b = {k: x[tokens].cuda().long() for k,x in data["inputs"].items()}
        b.update(seq_offsets=torch.tensor(offsets,device="cuda"),total_tokens=len(tokens))
        mask = create_batch_dense_mask(b["seq_offsets"],total_tokens=len(tokens),device="cuda")
        idx = torch.searchsorted(tokens,rows["idx"][ids].long())
        assert torch.equal(tokens[idx],rows["idx"][ids].long())
        out = model(b,block_mask=mask,return_loss=False)
        legal = rows["legal"][ids].cuda().long()
        logits = out["logits"][idx.cuda()].gather(1,legal).float()
        logs.append(logits.masked_fill(rows["visits"][ids].cuda()==0,-1e9).log_softmax(1).cpu())
        values.append(out["value_logits"][idx.cuda()].float().softmax(1).cpu())
    return torch.cat(logs), torch.cat(values)


def metrics(rows, start, new):
    x,v0 = start
    y,v1 = new
    game = rows["game"]
    tune = game % 7 == 0
    lo,hi = .25,4.
    for _ in range(30):
        c = (lo+hi)/2
        if (((x[tune]*c).softmax(1)-y[tune].exp())*x[tune]).sum() > 0:
            hi = c
        else:
            lo = c
    score = .5*(1+rows["q"])
    def best(lp):
        return score.gather(1,lp.argmax(1,keepdim=True)).flatten()
    def error(v):
        return ((v-rows["wdl"]) @ torch.tensor([0.,.5,1.])).abs()
    return c, dict(absolute=((y.exp()-x.exp())*score).sum(1),
                   residual=((y.exp()-(x*c).softmax(1))*score).sum(1),
                   top1=best(y)-best(x),value_error_reduction=error(v0)-error(v1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["initial","plateau","golden"])
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--iteration",type=int)
    parser.add_argument("--baseline", type=int)
    parser.add_argument("--ema-dir", type=Path)
    args = parser.parse_args()
    if (args.baseline is None) != (args.ema_dir is None):
        parser.error("pass --baseline and --ema-dir together")
    torch.set_num_threads(1)
    repo = load_repo_config(CFG.base_config)
    vocab = MoveVocab.load(repo.vocab.path)
    encoder = BoardStateEncoder(repo.board_state)
    data = golden_data(vocab,encoder)
    rows = data["rows"]
    games = rows["game"]
    test = games % 7 != 0
    def interval(x):
        return bootstrap(games[test].numpy(),x[test].numpy())
    model = build_chess_model(build_hstu_chess_config(repo.model,move_vocab_size=len(vocab)),vocab=vocab).cuda()
    if args.stage == "golden":
        from preference_campaign import START, OUT as default_dir
        baseline = args.baseline if args.baseline is not None else START
        directory = args.ema_dir or default_dir
        if args.iteration is None:
            parser.error("golden requires --iteration")

        def prediction(i):
            weights = torch.load(directory / f"ema-{i:06}.pt",map_location="cpu",weights_only=True)
            model.load_state_dict(weights["model"])
            return predict(model,data)

        start = prediction(baseline)
        new = prediction(args.iteration)
        scale, gains = metrics(rows, start, new)
        report = dict(iteration=args.iteration, baseline=baseline, inverse_temperature=scale,
                      positions=int(test.sum()), games=int(games[test].unique().numel()),
                      **{k:interval(x) for k,x in gains.items()})
        print(report, flush=True)
        atomic_json(directory/f"golden-{args.iteration:06}.json", report)
        return
    root = OUT/"pilot" if args.stage=="initial" else Path("artifacts/square768_v2/objectives")
    state = json.loads((root/"state.json").read_text())
    if args.stage=="initial":
        assert state["iteration"]==1
        checkpoint = root/"actor-000000.pt"
        iteration = 0
    else:
        checkpoint = root/Path(state["checkpoint"]).name
        iteration = 1251
    store = SelfPlayStore(root/"replay",read_only=True)
    budget = int(CFG.learning.reuse*sum(store.index[g][1]["positions"]
                 for g in store.game_ids("train") if store.index[g][1]["iteration"]==iteration))
    assert budget > 0
    saved = torch.load(checkpoint,map_location="cpu",weights_only=False,mmap=True)
    report = dict(stage=args.stage,seed=args.seed,positions=int(test.sum()),
                  games=int(games[test].unique().numel()),budget=budget)
    results = {}
    start = {}
    path = OUT/f"{args.stage}-{args.seed}.json"
    for arm in ("hybrid","weighted","plain"):
        model.load_state_dict(saved["model"])
        learn = replace(CFG.learning,preference_transfer=arm=="hybrid",policy_surprise_enabled=arm=="weighted")
        t = Stage2Trainer(model=model,config=learn,move_vocab=vocab,encoder=encoder,device="cuda",
                          max_positions=513,run_seed=args.seed,compile_model=False)
        t.initialize_optimization(checkpoint)
        if not start:
            start["raw"] = predict(model,data)
            model.load_state_dict(t.ema_state_dict())
            start["ema"] = predict(model,data)
            model.load_state_dict(saved["model"])
        t.begin_phase(store,iteration=iteration,exposure_budget=budget)
        t.train(store,exposure_budget=budget)
        print(arm,t.steps,t.phase_exposures,flush=True)
        if not results:
            counts = t.reuse_counts
        assert counts == t.reuse_counts
        report[arm] = dict(steps=t.steps,exposures=t.phase_exposures)
        results[arm] = {}
        for kind in ("raw","ema"):
            if kind=="ema":
                model.load_state_dict(t.ema_state_dict())
            c, scores = metrics(rows,start[kind],predict(model,data))
            results[arm][kind] = scores
            report[arm][kind] = dict(inverse_temperature=c,**{k:interval(x) for k,x in scores.items()})
            if arm!="hybrid":
                report[arm][kind]["hybrid_minus_control"] = {
                    k:interval(results["hybrid"][kind][k]-x) for k,x in scores.items()}
        print(report[arm],flush=True)
        atomic_json(path,report)
        del t


if __name__=="__main__":
    main()
