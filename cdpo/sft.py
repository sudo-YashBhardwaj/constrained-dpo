"""Supervised fine-tuning on the GSM8K solutions; the result is the reference model for DPO."""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from transformers import set_seed

from cdpo.common import (collate, empty_cache, encode, format_prompt, get_device, load_model, load_tokenizer,
                         response_text, sequence_logps)


def batches(items, batch_size):
    """Yield batches forever, reshuffling the items at the start of each epoch."""
    while True:
        random.shuffle(items)
        for i in range(0, len(items), batch_size):
            yield items[i:i + batch_size]


def lr_scale(step, steps):
    """Linear warmup over the first 3% of the steps, then linear decay to 0; step counts from 1."""
    warmup = max(1, round(0.03 * steps))
    return min(step / warmup, (steps - step + 1) / (steps - warmup + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    parser.add_argument('--out', default='runs/sft')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--grad-accum', type=int, default=4)
    parser.add_argument('--max-len', type=int, default=512)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--grad-ckpt', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.smoke:  # only new defaults: explicit options still win
        parser.set_defaults(model='tiny', out='runs/sft_smoke')
        args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(vars(args), indent=2))
    set_seed(args.seed)
    device = get_device()
    tokenizer = load_tokenizer(args.model)
    model = load_model(args.model, device)
    model.train()  # gradient checkpointing is only active in training mode
    if args.grad_ckpt:
        model.activation_checkpointing_enable()

    data = Path('data/smoke' if args.smoke else 'data') / 'sft_train.jsonl'
    rows = [json.loads(line) for line in data.read_text().splitlines()]
    items = [encode(tokenizer, format_prompt(tokenizer, row['question']), response_text(tokenizer, row['solution']),
                    args.max_len) for row in rows]
    items = [item for item in items if item is not None]
    print(f'skipped {len(rows) - len(items)} of {len(rows)} examples longer than {args.max_len} tokens')
    steps = 3 if args.smoke else args.epochs * math.ceil(len(items) / args.batch_size) // args.grad_accum
    print(f'device {device}, {steps} optimizer steps', flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    stream = batches(items, args.batch_size)
    total, logged, start = 0.0, 0, time.time()
    with open(out / 'train.jsonl', 'w', buffering=1) as log:
        for step in range(1, steps + 1):
            lr = args.lr * lr_scale(step, steps)
            for group in optimizer.param_groups:
                group['lr'] = lr
            for _ in range(args.grad_accum):
                batch = {name: x.to(device) for name, x in collate(next(stream), tokenizer.pad_token_id).items()}
                [(logp, n)] = sequence_logps(model, batch['input_ids'], batch['attention_mask'], [batch['resp_mask']])
                loss = -logp.sum() / n.sum() / args.grad_accum
                loss.backward()
                total += loss.detach()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            mem_gb = empty_cache(device)
            if step % 10 == 0 or step == steps:  # loss is the mean since the previous line
                line = json.dumps({'step': step, 'loss': round(total.item() / (step - logged), 4),
                                   'lr': round(lr, 10), 'sec': round(time.time() - start, 1),
                                   'mem_gb': round(mem_gb, 2)})
                log.write(line + '\n')
                print(line, flush=True)
                total, logged = 0.0, step

    model.save_pretrained(out / 'model')
    tokenizer.save_pretrained(out / 'model')


if __name__ == '__main__':
    main()
