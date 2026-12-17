import pytest
import torch
from imba_chess.self_play.config import LearningConfig, load_config
from imba_chess.self_play.losses import self_play_loss
from imba_chess.eval.gumbel_search import raw_completed_q


def test_preference_config():
    cfg = load_config("config/self_play_preference_v1.toml")
    assert cfg.learning.preference_transfer
    assert not LearningConfig().preference_transfer
    with pytest.raises(ValueError, match="uniform"):
        LearningConfig(preference_transfer=True, policy_surprise_enabled=True)


def test_raw_completion():
    assert raw_completed_q(.2, [0., 0., 0.], [1, 2, 0], [.8, -.4, 0.]) == pytest.approx([.8, -.4, .2])


def test_preference_loss():
    lp = torch.tensor([[.75,.25,1.],[.5,.5,1.]]).log().requires_grad_()
    logits = torch.zeros(2,3,requires_grad=True)
    q = torch.tensor([[0.,1.,90.],[1.,0.,0.]],requires_grad=True)
    batch = dict(supervised_indices=torch.arange(2), legal_ids=torch.arange(3).repeat(2,1),
                 legal_mask=torch.tensor([[True, True, False]]*2),
                 policy=torch.tensor([[0.,1.,0.],[1.,0.,0.]]),
                 value_target=torch.tensor([[0.,1.,0.]]*2), actor_log_priors=lp,
                 actor_prior_available=torch.ones(2,dtype=torch.bool),
                 completed_q=q, policy_eligible=torch.tensor([True,False]))
    out = dict(logits=logits,value_logits=torch.zeros(2,3))
    result = self_play_loss(out,batch,value_weight=0,auxiliary_value_weight=0)
    assert result['policy_expected_gain'].item() == pytest.approx(.25)
    expected = .5*(torch.log(torch.tensor(2.))+.5*torch.log(torch.tensor(4/3))-2.5)
    torch.testing.assert_close(result['loss'], expected)
    result['loss'].backward()
    assert logits.grad[0,1] < 0 and logits.grad[0,0] > 0
    assert not logits.grad[1].any() and not logits.grad[:,2].any()
    assert lp.grad is None and q.grad is None
    batch['policy_eligible'].zero_()
    assert self_play_loss(out,batch,value_weight=0,auxiliary_value_weight=0)['loss'].item() == 0


def test_preference_replay_alignment():
    from tests.test_self_play import mate_game, VOCAB, ENCODER
    from imba_chess.self_play.dataset import reconstruct, collate_self_play

    game = mate_game()
    kwargs = dict(move_vocab=VOCAB, encoder=ENCODER, max_positions=128,
                  learning=LearningConfig(preference_transfer=True, auxiliary_value_weight=0))
    with pytest.raises(ValueError, match="saved actor priors"):
        reconstruct(game, **kwargs)
    for target in game["targets"]:
        target["root_log_priors"] = [0.] * len(target["policy"])
        target["visits"][0] = 1
        target["qvalues"][0] = .8
    batch = collate_self_play([reconstruct(game, **kwargs)])
    q = batch["completed_q"]
    assert q.shape == batch["policy"].shape
    assert (q[:, 0] == .8).all()
    assert (q[:, 1] == .4).all()
    assert (q[~batch["legal_mask"]] == 0.).all()
