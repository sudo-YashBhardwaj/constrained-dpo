"""Evaluate a run: likelihood drops and preferences on held-out pairs, and greedy accuracy on GSM8K."""
import argparse
import json
import math
import re
from pathlib import Path

import torch
from transformers import GenerationConfig

from cdpo.common import (autocast, collate, empty_cache, encode_pairs, format_prompt, get_device, load_model,
                         load_tokenizer, sequence_logps)
from cdpo.objectives import Buffer, dpo_loss, drops

# A fraction or mixed number (2/3, 5 1/3), else a plain number; the minus in '10-3' is a subtraction, not a sign.
NUMBER = r'(?:(?<!\d)-)?(?:(?:\d+ )?\d+/0*[1-9]\d*|\d*\.?\d+)'


def parse_answer(text):
    """The first number after '####', else the last number in the text, else None."""
    text = re.sub(r'\$|(?<=\d),(?=\d{3})', '', text)
    numbers = re.findall(NUMBER, text.partition('####')[2])[:1] or re.findall(NUMBER, text)[-1:]
    if not numbers:
        return None
    parts = [part.partition('/') for part in numbers[0].split()]
    return sum(float(top) / float(bottom or 1) for top, _, bottom in parts)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))


def evaluate_pairs(model, tokenizer, pairs, beta, batch_size):
    """Return (metrics, rows) for pairs that carry the reference fields of ref_cache.py."""
    kept = encode_pairs(tokenizer, pairs, max_len=math.inf)  # ref_cache.py already skipped the long ones
    logps = []
    for i in range(0, len(kept), batch_size):
        group, chosen, rejected = zip(*kept[i:i + batch_size])
        batch = {name: x.to(model.device) for name, x in collate(chosen + rejected, tokenizer.pad_token_id).items()}
        with torch.no_grad():
            (logp, _), (ans, _) = sequence_logps(model, batch['input_ids'], batch['attention_mask'],
                                                 [batch['resp_mask'], batch['ans_mask']])
        logps.append(torch.stack([*logp.view(2, -1), ans[:len(group)]]).cpu())
        empty_cache(model.device)
    pc, pr, pc_ans = torch.cat(logps, dim=1)
    rc, rr, nc, nr, rc_ans = (torch.tensor([pair[name] for pair in pairs]) for name in ('rc', 'rr', 'nc', 'nr', 'rc_ans'))
    D = drops(pc, rc, nc)
    loss, margin = dpo_loss(pc, pr, rc, rr, beta)
    buffer = Buffer(D.tolist())
    metrics = {'D_mean': D.mean().item(), 'displaced': (D > 0).float().mean().item(),
               'cvar10': buffer.cvar(0.1), 'cvar20': buffer.cvar(0.2),
               'pref_acc': (margin > 0).float().mean().item(), 'dev_dpo_loss': loss.item(),
               'ans_drop': (rc_ans - pc_ans).mean().item(), 'ans_displaced': (rc_ans > pc_ans).float().mean().item(),
               'rej_drop': ((rr - pr) / nr).mean().item()}
    rows = [{'id': pair['id'], 'D': d, 'margin': m} for pair, d, m in zip(pairs, D.tolist(), margin.tolist())]
    return metrics, rows


def generate(model, tokenizer, prompts, max_new_tokens):
    """Greedy continuations of a batch of prompts, as text."""
    # generate() fills every unset or None field from the model's saved config (Qwen's samples, with a
    # repetition penalty), so replace that config as well.
    config = GenerationConfig(do_sample=False, repetition_penalty=1.0, max_new_tokens=max_new_tokens,
                              eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    model.generation_config = config
    inputs = tokenizer(prompts, add_special_tokens=False, padding=True, padding_side='left',
                       return_tensors='pt').to(model.device)
    with torch.no_grad(), autocast(model.device):
        output = model.generate(**inputs, generation_config=config)
    return tokenizer.batch_decode(output[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)


def evaluate_test(model, tokenizer, problems, batch_size, max_new_tokens):
    rows = []
    for i in range(0, len(problems), batch_size):
        group = problems[i:i + batch_size]
        texts = generate(model, tokenizer, [format_prompt(tokenizer, p['question']) for p in group], max_new_tokens)
        for problem, text in zip(group, texts):
            gold, pred = float(problem['answer']), parse_answer(text)
            rows.append({'id': problem['id'], 'gold': gold, 'pred': pred, 'correct': pred == gold, 'text': text})
        if i // batch_size % 5 == 4:
            print(f"{len(rows)}/{len(problems)} problems, {sum(row['correct'] for row in rows)} correct", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--model', help='default: <run>/model')
    parser.add_argument('--dev', default='data/ref/pairs_dev_k1.jsonl')
    parser.add_argument('--test', default='data/test.jsonl')
    parser.add_argument('--beta', type=float, default=0.1)
    parser.add_argument('--max-new-tokens', type=int, default=320)
    parser.add_argument('--batch-size', type=int, default=32, help='sequences: 32 prompts, or 16 pairs')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.smoke:  # only new defaults: explicit options still win
        parser.set_defaults(dev='data/smoke/ref/pairs_train_k1.jsonl', test='data/smoke/test.jsonl', max_new_tokens=32)
        args = parser.parse_args()
    args.model = args.model or f'{args.run}/model'

    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    (run / 'eval_config.json').write_text(json.dumps(vars(args), indent=2))  # config.json holds the training arguments
    tokenizer = load_tokenizer(args.model)
    model = load_model(args.model, get_device())
    model.eval()
    limit = 8 if args.smoke else None

    metrics, rows = evaluate_pairs(model, tokenizer, read_jsonl(args.dev)[:limit], args.beta, args.batch_size // 2)
    write_jsonl(run / 'dev_pairs.jsonl', rows)
    rows = evaluate_test(model, tokenizer, read_jsonl(args.test)[:limit], args.batch_size, args.max_new_tokens)
    write_jsonl(run / 'test_predictions.jsonl', rows)
    metrics['accuracy'] = sum(row['correct'] for row in rows) / len(rows)
    (run / 'eval.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
