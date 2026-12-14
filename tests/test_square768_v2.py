
import torch
from imba_chess.config import load_repo_config
from imba_chess.model import SquareHSTUV2, build_chess_model, build_hstu_chess_config
from imba_chess.model.checkpoint import load_initial_weights
from imba_chess.plateau import fresh_plateau, update_plateau
from tests.test_prefix_decode import _full_batch, _random_token_ids


def test_fresh_plateau_establishes_baseline():
    m = dict(game_count=5, token_count=30, loss_ce=2., value_loss=.65, top1_acc=.3, top10_acc=.8)
    state = update_plateau(fresh_plateau(5), m, 25000)
    assert state["best_loss"] == 2 and state["stale"] == 0
    assert update_plateau(state, m, 50000)["stale"] == 1


def test_square768_v2():
    torch.manual_seed(7)
    def build(suffix):
        cfg = load_repo_config(f"config/imba_chess_square768_v2{suffix}.toml")
        return build_chess_model(build_hstu_chess_config(cfg.model, move_vocab_size=1970))
    model = build("")
    assert isinstance(model, SquareHSTUV2)
    assert sum(p.numel() for p in model.parameters()) == 26443218
    bias = model.board_encoder.blocks[0].relative_bias
    assert bias.index.unique().numel() == 225
    with torch.no_grad():
        bias.table.normal_()
        scores = bias()
        torch.testing.assert_close(scores[0, :, 1, 18], scores[0, :, 27, 44])
        torch.testing.assert_close(scores[0, :, 1, 18], bias.table[:, 9, 8])

    rl = build("_aux3")
    load_initial_weights(rl, model.state_dict(), allow_missing_prefixes=("auxiliary_value_head.",))
    ids = _random_token_ids(8, seed=11)
    full = _full_batch(ids)
    output = rl(full, return_loss=False)
    assert output["auxiliary_value_logits"].shape == (8, 9)
    output["value_logits"][:, 0].sum().backward()
    for param in [rl.value_queries.weight, rl.value_projection.weight,
                  *(b.relative_bias.table for b in rl.board_encoder.blocks)]:
        assert param.grad.isfinite().all() and param.grad.abs().sum() > 0
    with torch.no_grad():
        expected = model.eval()(full, return_loss=False)
        torch.testing.assert_close(expected["value_logits"], output["value_logits"])
        # Avoid FP32 accumulation differences between batched and one-row projections.
        model.double()
        expected = model(full, return_loss=False)
        pre = model(_full_batch({k:v[:-1] for k,v in ids.items()}), return_loss=False, return_kv=True)
        decoded = model.forward_decode(new_token_batch={k:v[-1:] for k,v in ids.items()},
                                       positions=torch.tensor([7]), prefix_kv=pre["kv_caches"])
        for key in ("logits", "value_logits"):
            torch.testing.assert_close(decoded[key], expected[key][-1:], atol=1e-5, rtol=1e-5)
        model.value_projection.weight.zero_()
        ablated = model(full, return_loss=False)
        torch.testing.assert_close(ablated["logits"], expected["logits"])
        assert not torch.allclose(ablated["value_logits"], expected["value_logits"])


def test_v2_tensor_search_agrees_with_grouped_decode():
    from dataclasses import asdict, replace
    from tests.test_prefix_decode import _tiny_model
    from tests.test_tensor_decoder import request
    from tests.search_references import DecoderRunner

    cfg = replace(_tiny_model(1970).config, square_readout=True,
                  square_relative_bias=True, square_value_queries=4)
    model = build_chess_model(cfg).eval()
    with torch.inference_mode():
        model.board_encoder.blocks[0].relative_bias.table.normal_()
        merged = request(model, "cpu", depth=4)
        expected = model.forward_decode_grouped(**asdict(merged), one_query_per_game=True)
        actual = DecoderRunner(model, "tensor")(merged)
        for key in ("logits", "value_logits"):
            torch.testing.assert_close(actual[key], expected[key], atol=1e-5, rtol=1e-5)
