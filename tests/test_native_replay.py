"""Check replay against python-chess and the stored sparse targets."""

import chess
import pytest
import torch

from imba_chess.eval.gumbel_search import raw_completed_q
from imba_chess.self_play.config import load_config
from imba_chess.self_play.dataset import collate_self_play, reconstruct
from tests.test_self_play import ENCODER, VOCAB, mate_game

CONFIG = load_config("config/self_play_preference_beta15.toml").learning


def game(gid="g", prefix=None):
    g = mate_game(gid, prefix)
    for i, t in enumerate(g["targets"]):
        n = len(t["legal_ids"])
        t["root_log_priors"] = [-0.5 * j for j in range(n)]
        t["visits"][0] = 2
        t["qvalues"][0] = -0.25
        t["improved_wdl"] = [0., 0.25, 0.75]
        t["search_wdl"] = [0., 1., 0.]
        t["policy_training_weight"] = float(i != 1)
    return g


def sample(g):
    return reconstruct(g, move_vocab=VOCAB, encoder=ENCODER, max_positions=513, learning=CONFIG)


def test_replay_exact_batch():
    games = [game("one"), game("two", ["f2f3", "e7e5"])]
    batch = collate_self_play([sample(g) for g in games])
    assert batch["seq_offsets"].tolist() == [0, 5, 10]
    assert batch["supervised_indices"].tolist() == [1, 2, 3, 4, 8, 9]
    assert batch["policy_eligible"].tolist() == [True, False, True, True, True, False]
    assert batch["preference_beta"] == 15
    for offset, g in zip((0, 5), games):
        board = chess.Board()
        for ply, move in enumerate(g["prefix_moves"] + g["moves"], start=1):
            state = ENCODER.encode(board)
            for key, value in vars(state).items():
                assert batch[key][offset + ply].tolist() == value
            board.push_uci(move)
    for i, target in enumerate(t for g in games for t in g["targets"]):
        n = len(target["legal_ids"])
        assert batch["legal_mask"][i].sum() == n
        q = raw_completed_q(target["root_value"], target["root_log_priors"],
                            target["visits"], target["qvalues"])
        for key, row in (("policy", target["policy"]), ("legal_ids", target["legal_ids"]),
                         ("actor_log_priors", target["root_log_priors"]), ("completed_q", q)):
            assert torch.equal(batch[key][i, :n], torch.tensor(row))
            assert not batch[key][i, n:].any()


@pytest.mark.parametrize("field", ["legal_ids", "move_id", "root_log_priors", "policy",
                                   "improved_wdl", "visits", "termination", "outcome_white"])
def test_native_rejects_misaligned_replay(field):
    g = game()
    t = g["targets"][0]
    if field == "termination":
        g[field] = "stalemate"
    elif field == "outcome_white":
        g[field] = 0
    elif field == "move_id":
        t[field] = -1
    elif field == "legal_ids":
        t[field][0] = t[field][1]
    elif field in ("root_log_priors", "visits"):
        t[field].pop()
    else:
        t[field][0] = float("nan")
    with pytest.raises(ValueError):
        sample(g)
