"""Train a DPO variant from the reference model; the constrained ones also learn the multiplier lam."""
import argparse
import json
import math
import time
from pathlib import Path
from statistics import fmean

import torch
from transformers import set_seed

from cdpo.common import collate, empty_cache, encode_pairs, get_device, load_model, load_tokenizer, sequence_logps
from cdpo.objectives import Buffer, avg_term, cvar_term, dpo_loss, dpop_loss, drops, dual_step, sft_penalty
from cdpo.sft import batches, lr_scale

METHODS = ['dpo', 'sft_penalty', 'dpop', 'avg', 'cvar']


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=METHODS, required=True)
    parser.add_argument('--model', default='runs/sft/model')
    parser.add_argument('--pairs', default='data/ref/pairs_train_k1.jsonl')
    parser.add_argument('--out', help='default: runs/<method>')
    parser.add_argument('--beta', type=float, default=0.1)
    parser.add_argument('--lr', type=float, default=1e-6)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--grad-accum', type=int, default=4)
    parser.add_argument('--max-len', type=int, default=512)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--w', type=float, default=1.0)
    parser.add_argument('--lam-dpop', type=float, default=50.0)
    parser.add_argument('--eps', type=float, default=0.0)
    parser.add_argument('--alpha', type=float, default=0.2)
    parser.add_argument('--lam-lr', type=float, default=1.0)
    parser.add_argument('--lam-init', type=float, default=0.0)
    parser.add_argument('--buffer', type=int, default=256)
    parser.add_argument('--grad-ckpt', action='store_true')
    parser.add_argument('--no-save', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.smoke:  # only new defaults: explicit options still win
        parser.set_defaults(model='runs/sft_smoke/model', pairs='data/smoke/ref/pairs_train_k1.jsonl')
        args = parser.parse_args()
    args.out = args.out or f'runs/{args.method}' + ('_smoke' if args.smoke else '')
    return args


def forward(model, tokenizer, group, args, lam, t):
    """Return (loss, dpo) and the per-pair (margin, D, answer drop, rejected drop) of one micro-batch."""
    pairs, chosen, rejected = zip(*group)
    batch = {name: x.to(model.device) for name, x in collate(chosen + rejected, tokenizer.pad_token_id).items()}
    (logp, _), (ans, _) = sequence_logps(model, batch['input_ids'], batch['attention_mask'],
                                         [batch['resp_mask'], batch['ans_mask']])
    (pc, pr), pc_ans = logp.view(2, -1), ans[:len(pairs)]
    rc, rr, nc, nr, rc_ans = (torch.tensor([pair[name] for pair in pairs], device=model.device)
                              for name in ('rc', 'rr', 'nc', 'nr', 'rc_ans'))
    D = drops(pc, rc, nc)
    dpo, margin = dpo_loss(pc, pr, rc, rr, args.beta)
    if args.method == 'dpo':
        loss = dpo
    elif args.method == 'sft_penalty':
        loss = dpo + args.w * sft_penalty(pc, nc)
    elif args.method == 'dpop':
        loss, _ = dpop_loss(pc, pr, rc, rr, args.beta, args.lam_dpop)
    elif args.method == 'avg':
        loss = dpo + avg_term(D, lam, args.eps)
    elif args.method == 'cvar':
        loss = dpo + cvar_term(D, lam, t, args.alpha, args.eps)
    return torch.stack([loss, dpo]), torch.stack([margin, D, rc_ans - pc_ans, (rr - pr) / nr]).detach()


def main():
    args = parse_args()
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

    pairs = [json.loads(line) for line in Path(args.pairs).read_text().splitlines()]
    items = encode_pairs(tokenizer, pairs, args.max_len)
    steps = 3 if args.smoke else args.epochs * math.ceil(len(items) / args.batch_size) // args.grad_accum
    print(f'method {args.method}, device {device}, {steps} optimizer steps', flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    stream = batches(items, args.batch_size)
    buffer = Buffer(maxlen=args.buffer)
    lam, t = args.lam_init if args.method in ('avg', 'cvar') else 0.0, 0.0
    start = time.time()
    with open(out / 'train.jsonl', 'w', buffering=1) as log:  # line-buffered: every line is flushed
        for step in range(1, steps + 1):
            lr = args.lr * lr_scale(step, steps)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
            losses, stats, mem_gb = torch.zeros(2, device=device), [], 0.0
            # Sorting the step's pairs by length saves padding; the step stays the same mean over the same pairs.
            step_items = [item for _ in range(args.grad_accum) for item in next(stream)]
            step_items.sort(key=lambda item: max(len(item[1]['input_ids']), len(item[2]['input_ids'])))
            for i in range(0, len(step_items), args.batch_size):
                group = step_items[i:i + args.batch_size]
                loss_dpo, per_pair = forward(model, tokenizer, group, args, lam, t)
                loss_dpo = loss_dpo * len(group) / len(step_items)
                loss_dpo[0].backward()
                losses += loss_dpo.detach()
                stats.append(per_pair)
                mem_gb = max(mem_gb, empty_cache(device))
            margins, D, ans_drop, rej_drop = torch.cat(stats, dim=1).tolist()
            if step == 1:  # the policy still equals the reference
                print(f'largest |D| at step 0: {max(map(abs, D)):.2e}', flush=True)
                assert all(abs(d) < (1e-3 if device.type == 'cuda' else 1e-4) for d in D)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            mem_gb = max(mem_gb, empty_cache(device))

            buffer.extend(D)
            t = buffer.quantile(1 - args.alpha)
            if args.method == 'avg':
                lam = dual_step(lam, fmean(D) - args.eps, args.lam_lr)
            elif args.method == 'cvar':
                lam = dual_step(lam, buffer.cvar(args.alpha) - args.eps, args.lam_lr)

            loss, dpo = losses.tolist()
            row = {'step': step, 'loss': loss, 'dpo_loss': dpo, 'margin_mean': fmean(margins),
                   'reward_acc': fmean(m > 0 for m in margins), 'D_mean': fmean(D),
                   'displaced': fmean(d > 0 for d in D), 'cvar10': buffer.cvar(0.1), 'ans_drop': fmean(ans_drop),
                   'rej_drop': fmean(rej_drop), 'lam': lam, 't': t, 'lr': lr, 'sec': time.time() - start,
                   'mem_gb': mem_gb}
            log.write(json.dumps(row) + '\n')  # lam and t are the updated values, used from the next step on
            if step % 10 == 0 or step == steps:
                print(' '.join(f'{name} {value:.4g}' for name, value in row.items()), flush=True)

    if not args.no_save:
        model.save_pretrained(out / 'model')
        tokenizer.save_pretrained(out / 'model')


if __name__ == '__main__':
    main()
