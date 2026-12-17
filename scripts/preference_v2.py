"""Preference Transfer V2. Matched continuation experiments on frozen V1 replay.

Run from the repo root after pausing at 1301 and completing the golden evaluation.
Each bit in an arm name toggles 0.8, 0.9, 0.95 respectively. No campaign writes.
"""
import argparse
import json
import random
from pathlib import Path

import chess
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

import preference_gate as gate
from imba_chess.data.self_play_store import SelfPlayStore, atomic_json
from imba_chess.model import create_batch_dense_mask
from imba_chess.self_play.dataset import collate_self_play, reconstruct
from imba_chess.self_play.losses import self_play_loss

RUN = gate.OUT / "long" / "rl"
OUT = Path("artifacts/preference-v2/1301")
CHECKPOINT = RUN / "state-001301-collect-000055001.pt"
LEARN = gate.CFG.learning
STEPS = 24
SEEDS = (73, 107)
INPUTS = ("piece_ids", "seq_token_id", "turn_id", "castle_id", "ep_file_id",
          "halfmove_bucket_id", "fullmove_bucket_id", "prev_move_id")
MASKS = ("111", "000", "011", "101", "110", "100", "010", "001")
ARMS = [kind + bits for bits in MASKS for kind in ("main", "both")] + ["relative", "policy"]
# Single horizons at the combined 3 x 0.15 weight, plus full RMS replacement.
ARMS += [kind + "_matched" + bits for bits in MASKS if bits.count("1") == 1
         for kind in ("main", "both")] + ["relative_full"]


FOLLOWUP = ("main111", "main000", "both111", "both000", "both_light111", "both_light000")


def child(board, move_id, vocab, encoder):
    board.push_uci(vocab.decode(move_id))
    try:
        if board.is_game_over(claim_draw=True):
            return None
        state = encoder.encode(board)
        return {k: move_id if k == "prev_move_id" else getattr(state, k)
                for k in INPUTS if k != "seq_token_id"}
    finally:
        board.pop()


def attach(b, branches):
    """Append child tokens, each linked only to its actual history."""
    if not branches:
        raise ValueError("No eligible pairs in batch")
    roots, pairs, gaps = zip(*branches)
    b["parents"] = torch.tensor(roots).repeat_interleave(2)
    b["gap"] = torch.tensor(gaps, dtype=torch.float32)
    n = b["total_tokens"]
    b["pairs"] = torch.arange(n, n + len(roots)*2).view(-1, 2)
    for k in INPUTS:
        extra = (b[k][b["parents"]] if k == "seq_token_id" else
                 torch.tensor([c[k] for pair in pairs for c in pair], dtype=b[k].dtype))
        b[k] = torch.cat((b[k], extra))
    return b


def batch(games, rng, vocab, encoder):
    samples = [reconstruct(g, move_vocab=vocab, encoder=encoder, max_positions=513,
                           learning=LEARN) for g in games]
    b = collate_self_play(samples)
    branches = []
    for g, sample, start in zip(games, samples, b["seq_offsets"].tolist()):
        board = chess.Board()
        for m in g["prefix_moves"]:
            board.push_uci(m)
        # Random ply in each group of four. Rank by visits and prior, never by gap.
        phase = rng.randrange(4)
        for ply, t in enumerate(g["targets"]):
            if ply % 4 == phase and t["search_kind"] == "full":
                order = sorted((j for j, n in enumerate(t["visits"]) if n >= 16),
                               key=lambda j: (t["visits"][j], t["root_log_priors"][j]), reverse=True)
                if len(order) >= 2:
                    a, c = order[:2]
                    pair = [child(board, t["legal_ids"][i], vocab, encoder) for i in (a, c)]
                    if None not in pair:
                        root = start + sample["supervised_indices"][ply]
                        branches.append((root, pair, t["qvalues"][a] - t["qvalues"][c]))
            board.push_uci(t["move_uci"])
    return attach(b, branches)


def layout(offsets, n, parents):
    device = offsets.device
    idx = torch.arange(n, device=device)
    starts = offsets[torch.searchsorted(offsets, idx, right=True)-1]
    pos = idx - starts
    pos = torch.cat([pos, pos[parents]+1])
    last = torch.cat([idx, parents])
    allowed = torch.eye(len(pos), device=device, dtype=torch.bool)
    allowed[:, :n] = (idx >= starts[last, None]) & (idx <= last[:, None])
    return pos, allowed


def forward(model, b):
    """Square768 V2 with shared causal histories. Check against ordinary forward below."""
    content, initial = model._content_and_stream(b)
    pos, allowed = layout(b["seq_offsets"].to(content.device), b["total_tokens"],
                          b["parents"].to(content.device))
    x = model.position_embedding.at_positions(content, pos).unsqueeze(0)
    distance = pos[None, :] - pos[:, None]
    for layer in model.layers:
        assert layer._linear_dim == layer._attention_dim and layer._dropout_ratio == 0
        u, v, q, k = F.silu(layer._uvqk(layer._norm_input(x))).chunk(4, dim=-1)
        heads = [layer._reshape_uvqk_for_mm(z, layer._num_heads, layer._attention_dim)
                 for z in (q, k, v)]
        limit = layer._max_seq_len - 1
        bias = layer._ps_w[:, (distance + limit).clamp(0, 2*limit)].to(q.dtype)
        y = F.scaled_dot_product_attention(*heads, attn_mask=bias.masked_fill(~allowed, -torch.inf)[None])
        x = x + layer._o(u * layer._norm_attn_output(y.transpose(1, 2).reshape_as(u)))
    x = model.final_norm(x.squeeze(0))
    n = b["total_tokens"]
    logits = model.board_policy_logits(x[:n], initial[:n])
    features = model.value_head[:-1](model.board_value_input(x, initial))
    return dict(logits=logits, value_logits=model.value_head[-1](features),
                auxiliary_value_logits=model.auxiliary_value_head(features[:n]))


@torch.no_grad()
def parity(model, b):
    """Verify roots and sampled children against literal independent continuations."""
    model.eval()
    device = next(model.parameters()).device
    out = forward(model, b)
    n = b["total_tokens"]
    def plain(indices, offsets):
        part = {k: b[k][indices] for k in INPUTS}
        part.update(total_tokens=len(indices), seq_offsets=offsets)
        mask = create_batch_dense_mask(offsets.to(device), total_tokens=len(indices), device=device)
        return model(part, block_mask=mask, return_loss=False)
    ref = plain(torch.arange(n), b["seq_offsets"])
    def check(a, c):
        torch.testing.assert_close(a, c, atol=3e-4, rtol=2e-4)
    check(out["logits"], ref["logits"])
    check(out["value_logits"][:n], ref["value_logits"])
    for i in (0, 1, len(b["parents"])-2, len(b["parents"])-1):
        root = int(b["parents"][i])
        start = int(b["seq_offsets"][b["seq_offsets"] <= root][-1])
        idx = torch.tensor([*range(start, root+1), n+i])
        ref = plain(idx, torch.tensor([0, len(idx)]))
        check(out["value_logits"][n+i], ref["value_logits"][-1])


def prepare(vocab, encoder, directory=OUT, omit=()):
    manifest = json.loads((gate.GOLD / "positions.json").read_text())
    test = [p for p in manifest["positions"] if p["split"] == "test"]
    excluded = {p[k] for p in test for k in ("source_id", "game_id")}
    keys = {chess.Board(p["fen"])._transposition_key() for p in test}
    store = SelfPlayStore(RUN/"replay", read_only=True)
    ids = [g for g in store.game_ids("train") if g not in omit]
    random.Random(617).shuffle(ids)
    # Read each shard once, retaining only serialized training games.
    raw = {}
    for shard in store.active_shards():
        for row in pq.ParquetFile(RUN/"replay"/shard).read().to_pylist():
            raw[row["game_id"]] = row["trajectory"]
    for seed in SEEDS:
        rng = random.Random(seed)
        train, group, used, size = [], [], [], 0
        while len(train) < STEPS * LEARN.gradient_accumulation:
            g = json.loads(raw.pop(ids.pop()))
            if g["game_id"] in excluded or g["source_id"] in excluded:
                continue
            board = chess.Board()
            for m in g["prefix_moves"]:
                board.push_uci(m)
            for m in g["moves"]:
                if board._transposition_key() in keys:
                    break
                board.push_uci(m)
            else:
                n = 1 + len(g["prefix_moves"]) + len(g["moves"])
                if size + n > LEARN.microbatch_tokens:
                    train.append(batch(group, rng, vocab, encoder))
                    used.extend(x["game_id"] for x in group)
                    group, size = [], 0
                group.append(g)
                size += n
        stats = dict(games=len(used), positions=sum(len(b["supervised_indices"]) for b in train),
                     pairs=sum(len(b["gap"]) for b in train), max_tokens=max(len(b["turn_id"]) for b in train))
        print(seed, stats, flush=True)
        atomic_json(directory/f"train-{seed}.json", dict(stats, ids=used))
        torch.save(train, directory/f"train-{seed}.tmp")
        (directory/f"train-{seed}.tmp").replace(directory/f"train-{seed}.pt")


def mover_gap(child_logits):
    # Child WDL is for the opponent. Subtract opponent wins from opponent losses.
    p = child_logits.float().softmax(-1)
    score = p[..., 0] - p[..., 2]
    return score[:, 0] - score[:, 1]


def relative_loss(out, b):
    logits = out["value_logits"]
    pred = mover_gap(logits[b["pairs"].to(logits.device)])
    return F.smooth_l1_loss(pred, b["gap"].detach().to(logits.device), beta=.2)


def objective(out, b, arm, weight):
    assert arm in ARMS or arm in FOLLOWUP
    full = self_play_loss(out, b, value_weight=LEARN.value_weight,
                          auxiliary_value_weight=LEARN.auxiliary_value_weight)
    loss = full["weighted_policy_loss"]
    if arm.startswith(("main", "both")):
        loss = loss + LEARN.value_weight * full["value_loss"]
        for i, bit in enumerate(arm[-3:]):
            if bit == "1":
                scale = 3 if "_matched" in arm else 1
                loss = loss + scale * LEARN.auxiliary_value_weight * full[f"auxiliary_value_loss_{i}"]
    if arm.startswith(("both", "relative")):
        if "_light" in arm:
            weight /= 10
        if arm == "relative_full":
            weight *= 3
        loss = loss + weight * relative_loss(out, b)
    return loss


def calibrate(model, train):
    """Use only training batches. Match 1/3 of main value head gradient RMS."""
    params = list(model.value_head.parameters())
    norms = []
    for b in train[:8]:
        out = forward(model.train(), b)
        full = self_play_loss(out, b, auxiliary_value_weight=LEARN.auxiliary_value_weight)
        torch.testing.assert_close(objective(out, b, "main111", 0), full["loss"])
        def norm2(loss):
            grads = torch.autograd.grad(loss, params, retain_graph=True)
            return sum(g.square().sum() for g in grads).item()
        norms.append([norm2(full["value_loss"]), norm2(relative_loss(out, b))])
    main, rel = torch.tensor(norms).mean(0).sqrt().tolist()
    return dict(main=main, relative=rel, weight=main/(3*rel))


def fit(t, train, arm, weight):
    model = t.model.train()
    acc = LEARN.gradient_accumulation
    for j, b in enumerate(train):
        if j % acc == 0:
            t.optimizer.zero_grad(set_to_none=True)
        loss = objective(forward(model, b), b, arm, weight)
        (loss / acc).backward()
        if j % acc == acc-1:
            t._clip_gradients()
            t.optimizer.step()
            t.scheduler.step()
            with torch.no_grad():
                torch._foreach_lerp_(t.ema, [p.detach() for p in t._ema_parameters], 1-LEARN.ema_decay)


def reference(data, start, vocab, encoder):
    """Freeze the starting policy's two likeliest legal moves, before any updates."""
    rows = data["rows"]
    top = start[0].topk(2, dim=1).indices
    moves = rows["legal"].gather(1, top)
    q = rows["q"].gather(1, top)
    test, retained = [], []
    for offsets, tokens, ids in gate.packs(data, 3, limit=1024):
        b = {k: x[tokens].long() for k, x in data["inputs"].items()}
        b.update(seq_offsets=torch.tensor(offsets), total_tokens=len(tokens))
        idx = torch.searchsorted(tokens, rows["idx"][ids])
        assert torch.equal(tokens[idx], rows["idx"][ids])
        branches = []
        for i, root in zip(ids.tolist(), idx.tolist()):
            if rows["game"][i] % 7 == 0 or rows["visits"][i].sum() < 2:
                continue
            lo = int(data["offsets"][rows["game"][i]])
            board = chess.Board()
            for m in data["inputs"]["prev_move_id"][lo+2:int(rows["idx"][i])+1].tolist():
                board.push_uci(vocab.decode(m))
            assert list(encoder.encode(board).piece_ids) == b["piece_ids"][root].tolist()
            pair = [child(board, m, vocab, encoder) for m in moves[i].tolist()]
            if None not in pair:
                branches.append((root, pair, float(q[i, 0]-q[i, 1])))
                retained.append(i)
        b.update(ids=ids, idx=idx)
        test.append(attach(b, branches))
    return test, torch.tensor(retained)


@torch.no_grad()
def evaluate(model, test, rows):
    model.eval()
    logs, values, gaps = [], [], []
    for b in test:
        out = forward(model, b)
        ids = b["ids"]
        logits = out["logits"][b["idx"]].float().gather(1, rows["legal"][ids].cuda())
        logs.append(logits.masked_fill(rows["visits"][ids].cuda() == 0, -1e9).log_softmax(1))
        values.append(out["value_logits"][b["idx"]].float().softmax(1))
        gaps.append(mover_gap(out["value_logits"][b["pairs"]]) / 2)
    return tuple(torch.cat(x).cpu() for x in (logs, values, gaps))


def scores(rows, start, pred, target):
    # All scores higher is better. Convert [-1,1] to expected game points.
    _, gains = gate.metrics(rows, start[:2], pred[:2])
    gains["wdl"] = -(pred[1] - rows["wdl"]).square().sum(1)
    gains["gap"] = -(pred[2] - target).abs()
    gains["choice"] = (pred[2] >= 0).float() * target - target.clamp_min(0)
    gains["accuracy"] = ((pred[2] >= 0) == (target >= 0)).float()
    return gains


def setup():
    repo = gate.load_repo_config(gate.CFG.base_config)
    vocab = gate.MoveVocab.load(repo.vocab.path)
    encoder = gate.BoardStateEncoder(repo.board_state)
    config = gate.build_hstu_chess_config(repo.model, move_vocab_size=len(vocab))
    return vocab, encoder, gate.build_chess_model(config, vocab=vocab)


def main():
    import time
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--followup", action="store_true",
                        help="Double the data and train for two shuffled passes (96 steps).")
    follow = parser.parse_args().followup
    directory = OUT/"followup" if follow else OUT
    arms = FOLLOWUP if follow else ARMS
    torch.set_num_threads(1)
    assert LEARN.auxiliary_value_lambda == (.8, .9, .95)
    assert LEARN.preference_transfer and LEARN.value_weight == 1.
    state = json.loads((RUN/"state.json").read_text())
    assert state["iteration"] == 1301 and state["phase"] == "collect"
    assert state["config_id"] == gate.CFG.identifier and Path(state["checkpoint"]) == CHECKPOINT
    assert (RUN.parent/"STOP").exists() and (RUN.parent/"golden-001301.json").exists()
    directory.mkdir(parents=True, exist_ok=True)
    vocab, encoder, model = setup()
    if not all((OUT/f"train-{s}.pt").exists() for s in SEEDS):
        prepare(vocab, encoder)
    train = {s: torch.load(OUT/f"train-{s}.pt", weights_only=True) for s in SEEDS}
    if follow:
        omit = {gid for seed in SEEDS for gid in json.loads((OUT/f"train-{seed}.json").read_text())["ids"]}
        if not all((directory/f"train-{s}.pt").exists() for s in SEEDS):
            prepare(vocab, encoder, directory, omit)
        for seed in SEEDS:
            extra = torch.load(directory/f"train-{seed}.pt", weights_only=True)
            pool = train[seed] + extra
            rng = random.Random(seed)
            train[seed] = rng.sample(pool, len(pool)) + rng.sample(pool, len(pool))
    saved = torch.load(CHECKPOINT, map_location="cpu", mmap=True, weights_only=False)
    model.load_state_dict(saved["model"])
    model.cuda()
    print(torch.cuda.get_device_name(), saved["steps"], flush=True)
    for batches in train.values():
        parity(model, batches[0])
    cal = calibrate(model, train[SEEDS[0]])
    if follow:
        cal = json.loads((OUT/"config.json").read_text())["calibration"]
    print("gradient calibration", cal, flush=True)
    data = gate.golden_data(vocab, encoder)
    rows = data["rows"]
    original = gate.predict(model, data)
    test, idx = reference(data, original, vocab, encoder)
    parity(model, test[0])
    target = torch.cat([b["gap"] for b in test]) / 2
    start = evaluate(model, test, rows)
    for a, b in zip(start, original):
        torch.testing.assert_close(a, b, atol=3e-4, rtol=2e-4)
    initial = scores(rows, start, start, target)
    torch.save(dict(game=rows["game"], idx=idx, target=target, initial=initial), directory/"reference.pt")
    print("test pairs", len(idx), "clear pairs", int((target.abs() >= .05).sum()), flush=True)
    atomic_json(directory/"config.json", dict(steps=len(train[SEEDS[0]])//LEARN.gradient_accumulation, seeds=SEEDS, calibration=cal,
                                        arms=arms, checkpoint=str(CHECKPOINT), actor_id=state["actor_id"]))
    for arm in arms:
        for seed in SEEDS:
            path = directory/f"{arm}-{seed}.pt"
            if path.exists():
                continue
            tick = time.monotonic()
            torch.manual_seed(seed)
            model.load_state_dict(saved["model"])
            t = gate.Stage2Trainer(model=model, config=LEARN, move_vocab=vocab, encoder=encoder,
                                   device="cuda", max_positions=513, run_seed=seed, compile_model=False)
            t.initialize_optimization(CHECKPOINT)
            fit(t, train[seed], arm, cal["weight"])
            result = {}
            for kind in ("raw", "ema"):
                if kind == "ema":
                    model.load_state_dict(t.ema_state_dict())
                pred = evaluate(model, test, rows)
                result[kind] = scores(rows, start, pred, target)
                if follow:
                    result[kind]["expected_score"] = pred[1][:, 2] + .5 * pred[1][:, 1]
                    result[kind]["predicted_gap"] = pred[2]
                    result[kind]["reference_score"] = rows["wdl"][:, 2] + .5 * rows["wdl"][:, 1]
            del t
            torch.save(result, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
            print(arm, seed, round(time.monotonic()-tick, 1), "s", flush=True)


if __name__ == "__main__":
    main()
