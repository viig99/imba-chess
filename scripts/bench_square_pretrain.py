"""Compare compiled supervised steps on one fixed packed training batch."""
from dataclasses import replace
import json
from pathlib import Path
import statistics
import time

import torch

import train
from imba_chess.config import load_repo_config
from imba_chess.data.move_vocab import MoveVocab
from imba_chess.model import build_chess_model, build_hstu_chess_config, create_batch_block_mask


def measure(cfg, batch, vocab):
    torch.manual_seed(42)
    device = torch.device("cuda")
    model = build_chess_model(build_hstu_chess_config(cfg.model, move_vocab_size=len(vocab))).cuda()
    model = torch.compile(model, dynamic=True, fullgraph=True)
    optimizer = train._build_optimizer(model, cfg, device=device)
    times = []
    torch.cuda.reset_peak_memory_stats()
    for i in range(19):
        torch.cuda.synchronize()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            mask = create_batch_block_mask(batch['seq_offsets'].cuda(), total_tokens=int(batch['total_tokens']),
                                           device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(batch, block_mask=mask, return_loss=True)['loss']
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip_norm)
        optimizer.step()
        torch.cuda.synchronize()
        if i >= 4:
            times.append(time.perf_counter() - start)
        assert torch.isfinite(loss)
    return dict(parameters=sum(p.numel() for p in model.parameters()), seconds=times,
                peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                tokens_per_second=int(batch['total_tokens']) / statistics.median(times))


if __name__ == "__main__":
    torch.set_num_threads(1)
    cfg = load_repo_config("config/imba_chess_v4.toml")
    cfg = replace(cfg, dataset=replace(cfg.dataset, local_corpus_path="artifacts/corpus/v4_self_play_train_4096.parquet"),
                  dataloader=replace(cfg.dataloader, num_workers=0, prefetch_factor=None,
                                     persistent_workers=False, max_tokens_per_batch=8192))
    vocab = MoveVocab.load(cfg.vocab.path)
    loader = train.build_event_dataloader(lichess_dataset=train._make_dataset(cfg, split="train"),
                                          config=cfg, move_vocab=vocab)
    batch = next(iter(loader))
    result = dict(gpu=torch.cuda.get_device_name(), tokens=int(batch['total_tokens']),
                  games=int(batch['num_games']), torch=str(torch.__version__), models={})
    print(result, flush=True)
    compact = load_repo_config("config/imba_chess_square768.toml")
    for label, config in [('v4', cfg), ('square768', compact), ('v4-repeat', cfg)]:
        stats = measure(config, batch, vocab)
        print(label, stats['tokens_per_second'], flush=True)
        result['models'][label] = stats
        Path('docs/results/square-pretrain.json').write_text(json.dumps(result, indent=2)+'\n')
