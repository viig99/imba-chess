from pathlib import Path

import torch


def test_campaign_resumes_and_evaluates_before_advancing(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import preference_campaign as campaign

    run = tmp_path / "rl"
    run.mkdir()
    monkeypatch.setattr(campaign, "OUT", tmp_path)
    monkeypatch.setattr(campaign, "RUN", run)
    state = run / "state.json"
    campaign.atomic_json(state, dict(iteration=1276, phase="collect", halted=False))
    calls = []

    def record(script, *args):
        calls.append(script)
        if script == "run_self_play":
            target = args[args.index("--max-iterations") + 1]
            campaign.atomic_json(state, dict(iteration=target, phase="collect", halted=False))

    monkeypatch.setattr(campaign, "run", record)
    campaign.campaign()
    assert calls[:3] == ["extract_ema", "preference_gate", "run_self_play"]
    assert calls.count("preference_gate") == 20
    assert calls.count("run_self_play") == 19
    assert calls.count("preference_campaign") == 5
    assert calls[-1] == "run_stockfish_eval"
    assert campaign.read(state)["iteration"] == 1751


def test_temperature_control_removes_pure_scaling(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from preference_gate import metrics

    logits = torch.tensor([[1., 2.], [2., 1.]])
    rows = dict(game=torch.arange(2), q=torch.tensor([[0., 1.], [1., 0.]]),
                wdl=torch.tensor([[0., 0., 1.]]).repeat(2, 1))
    old = (logits.log_softmax(1), rows["wdl"])
    new = ((logits * 1.5).log_softmax(1), rows["wdl"])
    c, gains = metrics(rows, old, new)
    assert abs(c - 1.5) < 1e-5
    assert (gains["absolute"] > 0).all()
    assert gains["residual"].abs().max() < 1e-6
    assert not gains["top1"].any()
