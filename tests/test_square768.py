"""Integration checks for the supervised to self-play handoff."""
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from imba_chess.config import load_repo_config
from imba_chess.data.move_vocab import MoveVocab
from imba_chess.model import (
    HSTUChessModel,
    SquareHSTUChessModel,
    build_chess_model,
    build_hstu_chess_config,
)
from imba_chess.model.checkpoint import load_initial_weights
from imba_chess.self_play.config import load_config
from scripts.square768_transfer import compare, packs


def test_square768_handoff():
    vocab = MoveVocab.build_static()
    def model(path):
        cfg = build_hstu_chess_config(load_repo_config(path).model, move_vocab_size=len(vocab))
        return build_chess_model(cfg, vocab=vocab)

    start = model("config/imba_chess_square768.toml")
    assert isinstance(start, SquareHSTUChessModel)
    assert sum(p.numel() for p in start.parameters()) == 26_047_628
    rl = model(load_config(Path("config/self_play_square768.toml")).base_config)
    load_initial_weights(rl, start.state_dict(), allow_missing_prefixes=("auxiliary_value_head.",))
    assert rl.auxiliary_value_head.out_features == 9
    assert not rl.auxiliary_value_head.weight.count_nonzero()
    assert not rl.auxiliary_value_head.bias.count_nonzero()
    torch.testing.assert_close(rl.square_pair.weight, start.square_pair.weight)
    assert type(build_chess_model(replace(start.config, square_readout=False))) is HSTUChessModel
    vocab.token_to_id["e2e4"] = 0
    with pytest.raises(ValueError, match="canonical"):
        build_chess_model(start.config, vocab=vocab)


def test_transfer_game_boundaries_and_switch_counts():
    data = {"rows": {"game": torch.tensor([0, 0, 1, 2, 3]),
                     "split": torch.tensor([1, 1, 2, 1, 3])},
            "offsets": torch.tensor([0, 5, 8, 12, 16])}
    train = packs(data, 1, limit=6)
    assert [p[1].tolist() for p in train] == [list(range(5)), list(range(8, 12))]
    assert packs(data, 2)[0][2].tolist() == [2]
    y = torch.eye(2)
    old = torch.tensor([[.2, .8], [.1, .9]]).log()
    result = compare(y, old, old.flip(1))
    assert result["fixes"] == result["breaks"] == 1
    assert result["before_correct"] == result["after_correct"] == 1
