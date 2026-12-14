import json
import torch
from imba_chess.plateau import record_validation


def test_small_gains_and_restart(tmp_path):
    model = torch.nn.Linear(1, 1)
    path = tmp_path / "plateau.json"
    path.write_text(json.dumps(dict(games=10, tokens=20, iteration=0, patience=3, stale=0,
        anchor=dict(loss_ce=1., top1_acc=.4), thresholds=dict(loss_ce=-.002, top1_acc=.001),
        history=[], best_loss=1., best_iteration=0)))
    for i, (loss, acc) in enumerate([(0.999, .4), (.9985, .4), (.997, .4), (.997, .402),
                                     (.997, .402), (.997, .402), (.997, .402)], 1):
        metrics = dict(game_count=10, token_count=20, loss_ce=loss, top1_acc=acc)
        assert record_validation(path, metrics, i, model) == (i == 7)
    assert torch.load(tmp_path / "best_policy.pt")["iteration"] == 3
