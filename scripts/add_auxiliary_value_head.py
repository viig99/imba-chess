"""Turn a stage-1 checkpoint into a stage-2 initialization with zeroed auxiliary value heads.

The default Square768 configuration keeps an Aux3 head for checkpoint
compatibility. Its three losses are disabled during DRI-V2. This script adds
the zeroed head to a supervised checkpoint for run_self_play.py --initialize.
Pass --model-config config/imba_chess_v4_aux3.toml for the October lineage.
"""

import argparse
from pathlib import Path
import torch
from imba_chess.config import load_repo_config
from imba_chess.data.move_vocab import MoveVocab
from imba_chess.model import build_chess_model, build_hstu_chess_config
from imba_chess.model.checkpoint import load_initial_weights
from imba_chess.self_play.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="stage-1 checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-config", type=Path,
                        help="model config (defaults to base_config in config/self_play.toml)")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.model_config is None:
        args.model_config = Path(load_config("config/self_play.toml").base_config)
    repo = load_repo_config(args.model_config)
    model_config = build_hstu_chess_config(repo.model, move_vocab_size=len(MoveVocab.load(repo.vocab.path)))
    if not model_config.enable_auxiliary_value_head:
        raise ValueError(f"{args.model_config} has no auxiliary value head")
    model = build_chess_model(model_config, vocab=MoveVocab.load(repo.vocab.path))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    load_initial_weights(model, checkpoint, allow_missing_prefixes=("auxiliary_value_head.",))
    head = model.auxiliary_value_head
    if head.weight.count_nonzero() or head.bias.count_nonzero():
        raise ValueError("checkpoint already has auxiliary value head weights")
    torch.save({"model": model.state_dict()}, args.output)
    print(f"wrote {args.output}: auxiliary head {tuple(head.weight.shape)} zeroed")


if __name__ == "__main__":
    main()
