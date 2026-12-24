"""Regression coverage for packed square QKV and compiled SDPA strides."""

import pytest
import torch
import torch.nn.functional as F

from imba_chess.model.hstu_model import _SquareAttentionBlock
from imba_chess.model.square_hstu_v2 import RelativeSquareBias


def test_square_attention_shares_qkv_storage(monkeypatch):
    block = _SquareAttentionBlock(dim=64, num_heads=2)
    block.relative_bias = RelativeSquareBias(2)
    sdpa = F.scaled_dot_product_attention
    observed = []

    def check_layout(q, k, v, **kwargs):
        observed.append(len({t.untyped_storage().data_ptr() for t in (q, k, v)}))
        assert all(t.stride(-1) == 1 for t in (q, k, v))
        return sdpa(q, k, v, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", check_layout)
    block(torch.randn(3, 64, 64))
    assert observed == [1]


@pytest.mark.extended
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA SDPA stride regression")
@pytest.mark.parametrize("use_bias", [False, True])
def test_compiled_square_attention_strides(use_bias):
    torch.manual_seed(42)
    block = _SquareAttentionBlock(dim=64, num_heads=2)
    if use_bias:
        block.relative_bias = RelativeSquareBias(2)
        with torch.no_grad():
            block.relative_bias.table.normal_()
    block.cuda()
    compiled = torch.compile(block, dynamic=True, fullgraph=True)
    for boards in (32, 7):
        x = torch.randn(boards, 64, 64, device="cuda", requires_grad=True)
        grad = torch.randn_like(x)
        args = (x, *block.parameters())
        expected = block(x)
        actual = compiled(x)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
        reference = torch.autograd.grad(expected, args, grad)
        result = torch.autograd.grad(actual, args, grad)
        for a, b in zip(result, reference):
            torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-4)
