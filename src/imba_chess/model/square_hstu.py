"""History-conditioned source/destination scoring for the static chess vocabulary."""
import chess
import torch
from torch import nn

from imba_chess.data.move_vocab import MoveVocab
from .hstu_model import HSTUChessConfig, HSTUChessModel, _BOARD_ENCODER_DIM


class SquareHSTUChessModel(HSTUChessModel):
    """Give policy direct access to the same square features used by the history trunk."""

    def __init__(self, config: HSTUChessConfig):
        if not config.square_readout:
            raise ValueError("SquareHSTUChessModel requires square_readout")
        super().__init__(config)
        vocab = MoveVocab.build_static()
        if config.move_vocab_size != len(vocab):
            raise ValueError("Square readout requires the static UCI vocabulary")
        indices = []
        for i in range(len(vocab)):
            token = vocab.decode(i)
            if token.startswith("<"):
                indices.append(0)  # Special tokens use the zero diagonal entry.
            else:
                move = chess.Move.from_uci(token)
                indices.append(64 * move.from_square + move.to_square)
        self.register_buffer("move_pairs", torch.tensor(indices), persistent=False)
        self.square_condition = nn.Linear(config.model_dim, _BOARD_ENCODER_DIM)
        self.square_pair = nn.Linear(_BOARD_ENCODER_DIM, 64)

    def _board_features(self, piece_ids):
        squares = self.board_encoder.encode_squares(
            self.piece_square_embedding(piece_ids * 64 + self.square_ids)
        )
        return self.board_encoder.out_proj(squares.flatten(1)), squares

    def board_policy_logits(self, x, initial):
        logits = super().board_policy_logits(x, initial)
        # The global policy retains distinct scores for each promotion choice.
        squares = initial.to(x.dtype) * (1 + self.square_condition(x)[:, None])
        src, dst = self.square_pair(squares).chunk(2, dim=-1)
        scores = (src @ dst.transpose(1, 2)).flatten(1)
        # No legal move has identical source and destination.
        scores = torch.cat((torch.zeros_like(scores[:, :1]), scores[:, 1:]), dim=1)
        return logits + scores.index_select(1, self.move_pairs) / (32 ** 0.5)


def build_chess_model(config: HSTUChessConfig, *, vocab: MoveVocab | None = None):
    v2 = config.square_relative_bias or config.square_value_queries != 0
    if v2 and not config.square_readout:
        raise ValueError("V2 requires the square readout")
    if config.square_readout:
        if vocab is not None and vocab.token_to_id != MoveVocab.build_static().token_to_id:
            raise ValueError("Square readout requires canonical static UCI move IDs")
        if v2:
            from .square_hstu_v2 import SquareHSTUV2
            return SquareHSTUV2(config)
        return SquareHSTUChessModel(config)
    return HSTUChessModel(config)
