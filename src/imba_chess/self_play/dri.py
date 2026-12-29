"""DRI-V2 evidence. Search outputs are frozen when the game is collected."""

from dataclasses import dataclass, replace
import math
import random

import numpy as np

from imba_chess.eval.batch_scheduler import WorkRequest
from .config import DriV2Config


def _leaders(target):
    # Match the learner's packed float32 rows, including the first legal tie.
    ids = target["legal_ids"]
    a, b = (int(np.argmax(np.asarray(target[key], dtype=np.float32)))
            for key in ("root_log_priors", "policy"))
    return ids[a], ids[b]


def evidence_weight(target, ply, recipe):
    """Recover reliability × importance from two [suggested, original] scores."""
    evidence = target.get("dri_v2")
    if evidence is None:
        return 0.0  # Pre-DRI replay, warm-up, agreement or duplicate.
    if not isinstance(evidence, dict):
        raise ValueError("invalid DRI-V2 evidence")
    old, new = _leaders(target)
    if (old == new or (old, new) != (evidence.get("old"), evidence.get("new"))
            or not isinstance(evidence.get("reference"), str) or not evidence["reference"]):
        raise ValueError("DRI-V2 evidence does not match the frozen favorites")
    checks = evidence.get("checks")
    if (not isinstance(checks, (list, tuple)) or len(checks) != 2
            or any(not isinstance(pair, (list, tuple)) or len(pair) != 2 for pair in checks)
            or any(type(s) not in (int, float) or not 0 <= s <= 1 for pair in checks for s in pair)):
        raise ValueError("expected two paired DRI-V2 checks in game points")
    if (not recipe.min_ply <= ply <= recipe.max_ply or target.get("policy_training_weight", 1) <= 0
            or evidence.get("simulations") != recipe.simulations or evidence.get("lag") != recipe.lag):
        return 0.0
    gap = min(b - a for b, a in checks)
    return min(gap / recipe.full_gap, 1.0) if gap >= recipe.min_gap - 1e-12 else 0.0


def _reply_score(board, result, decode, simulations):
    if result.simulations != simulations or sum(result.visits) != simulations:
        raise ValueError("incomplete DRI-V2 reply search")
    loss, draw, win = result.improved_wdl
    if min(loss, draw, win) < -1e-12 or not math.isclose(loss + draw + win, 1., abs_tol=1e-5):
        raise ValueError("invalid DRI-V2 reply distribution")
    # The opponent is on move. A visited mating reply proves a loss for the mover.
    for token, visits in zip(result.legal_ids, result.visits, strict=True):
        if visits > 0:
            board.push_uci(decode(token))
            try:
                if board.is_checkmate():
                    return 0.0
            finally:
                board.pop()
    return min(1., max(0., loss + .5 * draw))


def _lagged(search):
    """Separate the previous model's root and leaf batches in a shared scheduler."""
    reply = None
    try:
        while True:
            try:
                request = search.send(reply)
            except StopIteration as done:
                return done.value
            reply = yield WorkRequest("dri_" + request.kind, request.payload)
    finally:
        search.close()


@dataclass
class ReplyChecks:
    """One stable object per worker, refreshed between moves of carried games."""

    recipe: DriV2Config
    previous: object
    reference: str | None = None

    def executors(self, runtime):
        return {**runtime.executors, **{"dri_" + k: v for k, v in self.previous.executors.items()}}

    def check(self, *, board, history, target, runtime, actor_id, game_id, search_config,
              max_positions, should_stop):
        recipe = self.recipe
        if (self.reference is None or target.get("policy_training_weight", 1) <= 0
                or not recipe.min_ply <= len(board.move_stack) <= recipe.max_ply
                or len(history.seq_token_id) + 1 + search_config.max_depth > max_positions):
            return
        old, new = _leaders(target)
        if old == new:
            return
        config = replace(search_config, simulations=recipe.simulations)
        checks = [[], []]
        evaluations = 0
        # The parent has already been appended. Only the next move id changes.
        # The caller records the actual played move before advancing the board.
        for token in (new, old):
            child = board.copy()
            move = runtime.move_vocab.decode(token)
            child.push_uci(move)
            outcome = child.outcome(claim_draw=True)
            if outcome is not None:
                score = .5 if outcome.winner is None else float(outcome.winner == board.turn)
                for pair in checks:
                    pair.append(score)
                continue
            history.record_played_move(move)
            for i, (model, owner) in enumerate(((runtime, actor_id), (self.previous, self.reference))):
                batch = history.build_batch_for_current_position(child)
                batch["game_id"] = [game_id]
                search = model.search_batch(
                    board=child, batch=batch, owner=(owner, game_id), config=config,
                    rng=random.Random(42), noise=0., should_stop=should_stop,
                )
                result = yield from (_lagged(search) if i else search)
                evaluations += result.neural_evaluations
                checks[i].append(_reply_score(
                    child, result, runtime.move_vocab.decode, recipe.simulations
                ))
        target["dri_v2"] = dict(
            old=old, new=new, checks=checks, reference=self.reference, lag=recipe.lag,
            simulations=recipe.simulations, evaluations=evaluations,
        )


class HistoryFilter:
    """Keep only the first policy turn at each exact prefix per collection phase."""

    def __init__(self, recipe):
        self.recipe = recipe
        self.seen = set()

    def record(self, game, counts):
        if game["split"] != "train":
            return
        # Fixed separator prevents a concatenation ambiguity for promotion moves.
        prefix = " ".join(game["prefix_moves"])
        for i, (target, move) in enumerate(zip(game["targets"], game["moves"], strict=True)):
            ply = game["takeover_ply"] + i
            if ply > self.recipe.max_ply:
                break
            if ply >= self.recipe.min_ply and target.get("policy_training_weight", 1) > 0:
                evidence = target.get("dri_v2")
                if evidence:
                    counts["dri_neural_evaluations"] += evidence["evaluations"]
                    if prefix in self.seen:
                        del target["dri_v2"]
                        counts["dri_duplicates"] += 1
                    else:
                        counts["dri_checked"] += 1
                        counts["dri_supported"] += evidence_weight(target, ply, self.recipe) > 0
                self.seen.add(prefix)
            prefix = f"{prefix} {move}" if prefix else move
