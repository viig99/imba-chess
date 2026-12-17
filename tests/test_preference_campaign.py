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
    campaign.atomic_json(state, dict(iteration=1301, phase="collect", halted=False))
    calls = []

    def record(script, *args):
        calls.append(script)
        if script == "run_self_play":
            target = args[args.index("--max-iterations") + 1]
            campaign.atomic_json(state, dict(iteration=target, phase="collect", halted=False))

    monkeypatch.setattr(campaign, "run", record)
    campaign.campaign()
    assert calls[:3] == ["run_self_play", "extract_ema", "preference_gate"]
    assert calls.count("preference_gate") == 18
    assert calls.count("run_self_play") == 18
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


def test_main_only_migration_preserves_moments_by_parameter(monkeypatch):
    from dataclasses import replace
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import preference_campaign as campaign

    old = campaign.load_config(campaign.PREVIOUS)
    new = campaign.load_config(campaign.CONFIG)
    assert new == replace(old, learning=replace(old.learning, auxiliary_value_weight=0.0))
    assert new.learning.preference_transfer and new.learning.value_search_mix == .5
    assert new.learning.value_search_source == "improved_wdl"

    model = torch.nn.Module()
    model.before = torch.nn.Linear(2, 3)
    model.auxiliary_value_head = torch.nn.Linear(2, 9)
    model.after = torch.nn.Linear(2, 3)
    def optimizer():
        groups = campaign.build_decay_param_groups(model, weight_decay=old.learning.weight_decay)
        return torch.optim.AdamW(groups)
    src = optimizer()
    for i, p in enumerate(model.parameters()):
        p.grad = torch.full_like(p, i + 1.)
    src.step()
    saved = src.state_dict()
    campaign.drop_auxiliary_moments(model, saved, old.learning)
    model.auxiliary_value_head.requires_grad_(False)
    dst = optimizer()
    dst.load_state_dict(saved)
    assert len(dst.state) == 4
    for p in model.parameters():
        if p.requires_grad:
            for name, value in src.state[p].items():
                torch.testing.assert_close(dst.state[p][name], value)
        else:
            assert p not in dst.state
