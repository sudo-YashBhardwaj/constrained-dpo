"""GSM8K data: clean the solutions, corrupt k of their numbers, and write the SFT, pair and test files."""
import argparse
import json
import random
import re
from pathlib import Path

import datasets

NUMBER = re.compile(r'\d*\.\d+|\d+')


def clean(answer):
    """Return (solution, final), without <<...>> annotations and thousands separators."""
    text = re.sub(r'<<.*?>>', '', answer)
    text = re.sub(r'(?<=\d),(?=\d{3})', '', text)
    body, final = (part.strip() for part in text.split('####'))
    return f'{body}\n#### {final}', final


def change(number, rng):
    """Return a different number: an integer moves by up to 3, a decimal gets a new last digit."""
    if '.' in number:
        return number[:-1] + rng.choice([d for d in '0123456789' if d != number[-1]])
    return str(rng.choice([int(number) + d for d in (-3, -2, -1, 1, 2, 3) if int(number) + d >= 0]))


def corrupt(solution, k, rng):
    """Change the final answer and k - 1 body numbers; return (corrupted, n_changed)."""
    numbers = list(NUMBER.finditer(solution))  # the last one is the final answer
    # Draw a value for every number and a full order, so the draws do not depend on k and edits are nested.
    values = [change(m.group(), rng) for m in numbers]
    order = list(range(len(numbers) - 1))
    rng.shuffle(order)
    picked = [len(numbers) - 1] + order[:k - 1]
    for i in sorted(picked, reverse=True):  # right to left, so earlier positions stay valid
        start, end = numbers[i].span()
        solution = solution[:start] + values[i] + solution[end:]
    return solution, len(picked)


def make_pairs(rows, k, seed):
    """One pair per problem, seeded by its id so that file order does not matter."""
    pairs = []
    for row in rows:
        rejected, n_changed = corrupt(row['solution'], k, random.Random(f"{seed}-{row['id']}"))
        pairs.append({'id': row['id'], 'question': row['question'], 'chosen': row['solution'],
                      'rejected': rejected, 'k': k, 'n_changed': n_changed})
    return pairs


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    print(f'{path}: {len(rows)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--k', type=int, nargs='+', default=[1, 2, 4, 8])
    parser.add_argument('--dev-size', type=int, default=500)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    out = Path('data/smoke' if args.smoke else 'data')
    run = Path('runs/data_smoke' if args.smoke else 'runs/data')
    out.mkdir(parents=True, exist_ok=True)
    run.mkdir(parents=True, exist_ok=True)
    (run / 'config.json').write_text(json.dumps(vars(args), indent=2))

    gsm8k = datasets.load_dataset('openai/gsm8k', 'main')
    problems = [{'id': f'train-{i}', 'question': row['question'], 'solution': clean(row['answer'])[0]}
                for i, row in enumerate(gsm8k['train'])]
    test = [{'id': f'test-{i}', 'question': row['question'], 'answer': clean(row['answer'])[1]}
            for i, row in enumerate(gsm8k['test'])]
    random.Random(args.seed).shuffle(problems)
    dev_size = 8 if args.smoke else args.dev_size
    splits = {'train': problems[dev_size:], 'dev': problems[:dev_size]}
    if args.smoke:
        splits['train'], test = splits['train'][:16], test[:8]

    write_jsonl(out / 'sft_train.jsonl', splits['train'])
    write_jsonl(out / 'test.jsonl', test)
    for split, rows in splits.items():
        for k in args.k:
            write_jsonl(out / f'pairs_{split}_k{k}.jsonl', make_pairs(rows, k, args.seed))

    example = make_pairs(splits['train'][:1], 1, args.seed)[0]
    print(f"\nk = 1 pair {example['id']}\n\nQuestion: {example['question']}"
          f"\n\nChosen:\n{example['chosen']}\n\nRejected:\n{example['rejected']}")


if __name__ == '__main__':
    main()
