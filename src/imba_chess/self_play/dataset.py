"""Full accepted histories, sparse continuation policy targets and outcome WDL."""

import math
from functools import lru_cache

import imba_chess_native as native
import torch
from imba_chess.data.event_builder import BOS_TOKEN_ID, EVENT_TOKEN_ID, TARGET_IGNORE_INDEX
from imba_chess.data.collate import collate_jagged_batch
from imba_chess.data.self_play_store import validate_game
from .dri import evidence_weight


def outcome_wdl(outcome_white, white_to_move):
    outcome = outcome_white if white_to_move else -outcome_white
    return [float(outcome == -1), float(outcome == 0), float(outcome == 1)]


def smoothed_search_wdl(game, decay, source="search_wdl"):
    """Completed-game TD-style target, current-position side-to-move POV.

    y_t = (1-decay) s_t + decay * swap(y_{t+1}), s_t the target's `source` WDL
    (search_wdl or improved_wdl); y_T is the actual terminal outcome. Uses all
    continuation plies BEFORE batching. Missing historical search distributions
    are errors, not raw-root substitutes.
    """
    validate_game(game)
    return _smoothed_search_wdl(game, decay, source)


def _smoothed_search_wdl(game, decay, source="search_wdl"):
    """smoothed_search_wdl for an already validated game."""
    if not math.isfinite(decay) or not 0 <= decay <= 1:
        raise ValueError("auxiliary value decay must be in [0, 1]")
    targets = game["targets"]
    terminal_white_to_move = (game["takeover_ply"] + len(targets)) % 2 == 0
    following = outcome_wdl(game["outcome_white"], terminal_white_to_move)
    result = [None] * len(targets)
    for index in range(len(targets) - 1, -1, -1):
        search = targets[index].get(source)
        if search is None:
            raise ValueError(f"auxiliary value training requires recorded {source} at every ply")
        following = [(1 - decay) * p + decay * q
                     for p, q in zip(search, following[::-1])]
        result[index] = following
    return result


def _future_wdl(targets, index, source, plies, outcome):
    rows = [t.get(source) for t in targets[index + 1:index + 1 + plies]]
    return native.replay_future(rows, plies, outcome, source)


def policy_weights(targets, *, learning=None):
    """Compute detached weights over one complete continuation, never a batch.

    Missing priors retain multiplier one and do not enter normalization.
    """
    surprise = [
        native.replay_surprise(t["policy"], t["root_log_priors"])
        if t.get("root_log_priors") is not None else 0.0
        for t in targets
    ]
    return _weights(targets, surprise, learning)


def _weights(targets, surprise, learning):
    base = [t.get("policy_training_weight", 1.0) for t in targets]
    eligible = [i for i, t in enumerate(targets)
                if base[i] > 0 and t.get("root_log_priors") is not None]
    weights, clipped = [1.0] * len(targets), [False] * len(targets)
    if learning is not None and learning.policy_surprise_enabled and eligible:
        mean = math.fsum(surprise[i] for i in eligible) / len(eligible)
        if mean > 0:
            fraction, cap = learning.policy_surprise_fraction, learning.policy_surprise_cap
            raw = [(1 - fraction) + fraction * surprise[i] / (mean + 1e-8) for i in eligible]
            bounded = [min(cap, u) for u in raw]
            normalizer = math.fsum(bounded) / len(bounded)
            for i, u, r in zip(eligible, bounded, raw):
                weights[i], clipped[i] = u / normalizer, r > cap
    eligible_set = set(eligible)
    return dict(policy_training_weight=[b * w for b, w in zip(base, weights)],
                policy_surprise_weight=weights, policy_surprise=surprise,
                policy_surprise_eligible=[i in eligible_set for i in range(len(targets))],
                policy_eligible=[b > 0 for b in base], policy_surprise_clipped=clipped)


@lru_cache(maxsize=8)
def _encoder(move_vocab, settings):
    # Cache the dense UCI lookup table across games, never a trajectory.
    ep = {"fen": 0, "legal": 1, "xfen": 2}[settings.en_passant]
    clocks = (settings.halfmove_max, settings.halfmove_bucket_size,
              settings.fullmove_max, settings.fullmove_bucket_size)
    tokens = (BOS_TOKEN_ID, EVENT_TOKEN_ID, TARGET_IGNORE_INDEX)
    return native.ReplayEncoder(move_vocab.token_to_id, move_vocab.start_id, ep, clocks, tokens)


def reconstruct(game, *, move_vocab, encoder, max_positions, learning=None):
    """Rebuild one trajectory in Rust. Python owns recipe settings and metadata."""
    validate_game(game)
    targets = game["targets"]
    preference = learning is not None and learning.preference_transfer
    sample = _encoder(move_vocab, encoder.config).reconstruct(
        game, max_positions,
        learning.value_search_mix if learning else 0.,
        learning.value_future_mix if learning else 0.,
        learning.value_future_plies if learning else 1,
        learning.value_search_source if learning else "search_wdl",
        preference,
    )
    first = game["takeover_ply"] + 1
    sample.update(
        game_id=game["game_id"],
        game_result_white=game["outcome_white"],
        has_value_target=[False] * first + [True] * len(targets),
        supervised_indices=list(range(first, first + len(targets))),
        legal_ids=[t["legal_ids"] for t in targets],
        policy=[t["policy"] for t in targets],
        actor_log_priors=[t.get("root_log_priors") for t in targets],
    )
    if preference:
        sample["preference_beta"] = learning.preference_beta
        if learning.dri_v2 is not None:
            sample["dri_v2"] = learning.dri_v2
            sample["dri_weight"] = [
                evidence_weight(t, game["takeover_ply"] + i, learning.dri_v2)
                for i, t in enumerate(targets)
            ]
    sample.update(_weights(targets, sample["policy_surprise"], learning))
    if learning is not None and learning.auxiliary_value_weight > 0:
        if isinstance(learning.auxiliary_value_lambda, tuple):
            # Per position: one WDL row per horizon, shape (horizons, 3).
            horizons = [_smoothed_search_wdl(game, decay, learning.value_search_source)
                        for decay in learning.auxiliary_value_lambda]
            sample["auxiliary_value_target"] = [list(rows) for rows in zip(*horizons)]
        else:
            sample["auxiliary_value_target"] = _smoothed_search_wdl(
                game, learning.auxiliary_value_lambda, learning.value_search_source
            )
    return sample


def collate_self_play(samples):
    packed = native.pack_replay(samples)
    pieces = torch.frombuffer(packed.pop("piece_ids"), dtype=torch.long).view(-1, 64)
    batch = collate_jagged_batch(samples, packed_pieces=pieces)
    indices, actor_priors = [], []
    offset = 0
    for sample in samples:
        indices.extend(offset + i for i in sample["supervised_indices"])
        actor_priors.extend(sample["actor_log_priors"])
        offset += len(sample["seq_token_id"])
    if not indices:
        raise ValueError("empty supervised batch")
    if any("auxiliary_value_target" in sample for sample in samples):
        if not all("auxiliary_value_target" in sample for sample in samples):
            raise ValueError("mixed auxiliary target availability in training batch")
        # Targets already correspond to supervised_indices, including offsets.
        batch["auxiliary_value_target"] = torch.tensor(
            [row for sample in samples for row in sample["auxiliary_value_target"]],
            dtype=torch.float32,
        )
    if any("outcome_target" in sample for sample in samples):
        if not all("outcome_target" in sample for sample in samples):
            raise ValueError("mixed outcome target availability in training batch")
        batch["outcome_target"] = torch.tensor(
            [row for sample in samples for row in sample["outcome_target"]],
            dtype=torch.float32,
        )
    batch["supervised_indices"] = torch.tensor(indices, dtype=torch.long)
    # The bytearrays own the storage. frombuffer keeps each owner alive.
    for key, data in packed.items():
        dtype = {"legal_ids": torch.long, "legal_mask": torch.bool}.get(key, torch.float32)
        batch[key] = torch.frombuffer(data, dtype=dtype).view(len(indices), -1)
    if "completed_q" in batch:
        betas = {s.get("preference_beta", 10.0) for s in samples}
        if len(betas) != 1:
            raise ValueError("mixed preference coefficients in training batch")
        batch["preference_beta"] = betas.pop()
        recipes = {s.get("dri_v2") for s in samples}
        if len(recipes) != 1:
            raise ValueError("mixed DRI-V2 configurations in training batch")
        recipe = recipes.pop()
        if recipe is not None:
            batch["dri_weight"] = torch.tensor(
                [w for s in samples for w in s["dri_weight"]], dtype=torch.float32
            )
            batch["dri_coefficient"] = recipe.coefficient
            batch["dri_margin"] = math.log(recipe.odds)
    batch["actor_prior_available"] = torch.tensor(
        [p is not None for p in actor_priors], dtype=torch.bool
    )
    for key in ("policy_training_weight", "policy_surprise_weight", "policy_surprise",
                "policy_surprise_eligible", "policy_eligible", "policy_surprise_clipped"):
        batch[key] = torch.tensor([v for sample in samples for v in sample[key]])
    # CPU diagnostics avoid dynamic selection/quantiles in the compiled GPU loss.
    eligible = batch["policy_surprise_eligible"]
    surprises = batch["policy_surprise"][eligible].float()
    policy_eligible = batch["policy_eligible"]
    weights = batch["policy_surprise_weight"][policy_eligible].float()
    effective = batch["policy_training_weight"].float()
    batch["policy_weight_metrics"] = dict(
        eligible_surprise_mean=surprises.mean() if surprises.numel() else torch.tensor(0.),
        eligible_surprise_p95=torch.quantile(surprises, .95) if surprises.numel() else torch.tensor(0.),
        missing_actor_prior_fraction=(policy_eligible & ~batch["actor_prior_available"]).sum() / policy_eligible.sum().clamp_min(1),
        policy_weight_mean=weights.mean() if weights.numel() else torch.tensor(0.),
        policy_weight_max=weights.max() if weights.numel() else torch.tensor(0.),
        policy_weight_clipping_fraction=batch["policy_surprise_clipped"].sum() / eligible.sum().clamp_min(1),
        policy_weight_ess=effective.sum().square() / effective.square().sum().clamp_min(1e-38),
    )
    return batch
