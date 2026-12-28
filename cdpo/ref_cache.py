"""Precompute the reference model's log-probabilities for a pairs file."""
import argparse
import json
from pathlib import Path

import torch

from cdpo.common import (collate, encode, format_prompt, get_device, load_model, load_tokenizer, response_text,
                         sequence_logps)


def add_ref_logps(model, tokenizer, pairs, batch_size, max_len):
    """Return the pairs that fit in max_len, in order, with rc, rr, nc, nr and rc_ans added."""
    kept = []
    for pair in pairs:
        prompt = format_prompt(tokenizer, pair['question'])
        chosen, rejected = (encode(tokenizer, prompt, response_text(tokenizer, pair[name]), max_len)
                            for name in ('chosen', 'rejected'))
        if chosen is not None and rejected is not None:
            kept.append((pair, chosen, rejected))
    print(f'skipped {len(pairs) - len(kept)} of {len(pairs)} pairs longer than {max_len} tokens', flush=True)

    rows = []
    n_batches = -(-len(kept) // batch_size)
    for b in range(n_batches):
        group, chosen, rejected = zip(*kept[b * batch_size:(b + 1) * batch_size])
        batch = {name: x.to(model.device) for name, x in collate(chosen + rejected, tokenizer.pad_token_id).items()}
        with torch.no_grad():
            (logp, n), (ans, _) = sequence_logps(model, batch['input_ids'], batch['attention_mask'],
                                                 [batch['resp_mask'], batch['ans_mask']])
        (rc, rr), (nc, nr) = (x.view(2, -1).tolist() for x in (logp, n))
        for i, pair in enumerate(group):  # ans holds the chosen answers first
            rows.append({**pair, 'rc': rc[i], 'rr': rr[i], 'nc': nc[i], 'nr': nr[i], 'rc_ans': ans[i].item()})
        if (b + 1) % 50 == 0:
            print(f'batch {b + 1}/{n_batches}', flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='runs/sft/model')
    parser.add_argument('--pairs', default='data/pairs_train_k1.jsonl')
    parser.add_argument('--out', default='data/ref/pairs_train_k1.jsonl')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--max-len', type=int, default=512)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        args.model = 'runs/sft_smoke/model'
        args.pairs, args.out = 'data/smoke/pairs_train_k1.jsonl', 'data/smoke/ref/pairs_train_k1.jsonl'

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    run = Path('runs/ref_smoke' if args.smoke else f'runs/ref_{out.stem}')
    run.mkdir(parents=True, exist_ok=True)
    (run / 'config.json').write_text(json.dumps(vars(args), indent=2))

    model = load_model(args.model, get_device())
    model.eval()
    pairs = [json.loads(line) for line in Path(args.pairs).read_text().splitlines()]
    rows = add_ref_logps(model, load_tokenizer(args.model), pairs, args.batch_size, args.max_len)
    out.write_text(''.join(json.dumps(row) + '\n' for row in rows))

    gaps = [row['rc'] - row['rr'] for row in rows]
    print(f'{out}: {len(rows)} pairs, rc > rr in {sum(gap > 0 for gap in gaps) / len(gaps):.1%}, '
          f'mean rc - rr = {sum(gaps) / len(gaps):.3f} nats')


if __name__ == '__main__':
    main()
