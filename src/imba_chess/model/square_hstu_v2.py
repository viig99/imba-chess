"""Square768 V2. Shared displacement biases and a board-conditioned value pathway."""
import torch
from torch import nn
from torch.nn import functional as F

from .hstu_model import HSTUChessConfig, _BOARD_ENCODER_DIM
from .square_hstu import SquareHSTUChessModel


class RelativeSquareBias(nn.Module):
    """One learned table per head. Rows query columns, using key minus query."""
    def __init__(self, heads: int):
        super().__init__()
        self.table = nn.Parameter(torch.zeros(heads, 15, 15))
        square = torch.arange(64)
        rank, file = square // 8, square % 8
        dr = rank[None, :] - rank[:, None]
        df = file[None, :] - file[:, None]
        self.register_buffer("index", ((dr + 7) * 15 + df + 7).flatten(), persistent=False)

    def forward(self):
        return self.table.flatten(1).index_select(1, self.index).view(1, -1, 64, 64)


class SquareHSTUV2(SquareHSTUChessModel):
    def __init__(self, config: HSTUChessConfig):
        super().__init__(config)
        if config.square_relative_bias:
            for block in self.board_encoder.blocks:
                block.relative_bias = RelativeSquareBias(block.num_heads)
        if config.square_value_queries < 0:
            raise ValueError("square_value_queries must be nonnegative")
        if config.square_value_queries:
            if self.value_head is None:
                raise ValueError("Spatial value queries require a value head")
            width = config.square_value_queries * _BOARD_ENCODER_DIM
            self.value_queries = nn.Linear(config.model_dim, width)
            self.value_projection = nn.Linear(width, config.model_dim)

    def board_value_input(self, x, initial):
        if not self.config.square_value_queries:
            return x
        q = self.value_queries(x).view(len(x), 1, self.config.square_value_queries, _BOARD_ENCODER_DIM)
        squares = initial.to(q.dtype).unsqueeze(1)
        pooled = F.scaled_dot_product_attention(q, squares, squares)
        return x + self.value_projection(pooled.flatten(1))
