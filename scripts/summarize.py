"""Collect every evaluated run into results.csv and print a table averaged over seeds."""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean

PARAMS = {'sft_penalty': ['w'], 'dpop': ['lam_dpop'], 'avg': ['eps'], 'cvar': ['alpha', 'eps']}


def solved(run):
    """The ids of the test problems that a run answers correctly."""
    rows = [json.loads(line) for line in (run / 'test_predictions.jsonl').read_text().splitlines()]
    return {row['id'] for row in rows if row['correct']}


def summarize(run, sft):
    """One results row: what the run is, its eval numbers, and how it compares with the reference model."""
    config, metrics, reference = (json.loads(path.read_text()) for path in
                                  (run / 'config.json', run / 'eval.json', sft / 'eval.json'))
    method = config.get('method', 'sft')
    k = re.search(r'_k(\d+)', config.get('pairs', ''))
    return {'run': run.name, 'method': method, 'k': k[1] if k else '',
            'param': ' '.join(f'{name}={config[name]:g}' for name in PARAMS.get(method, [])), 'seed': config['seed'],
            **metrics, 'acc_vs_sft': metrics['accuracy'] - reference['accuracy'],
            'gained': len(solved(run) - solved(sft)), 'lost': len(solved(sft) - solved(run))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', default='runs')
    parser.add_argument('--seeds', type=int, nargs='+', help='seeds in the table (default: all); results.csv has every run')
    args = parser.parse_args()
    runs = Path(args.runs)

    # The <name>_smoke folders come from running a script with --smoke by hand.
    folders = [path.parent for path in sorted(runs.glob('*/eval.json')) if not path.parent.name.endswith('_smoke')]
    rows = [summarize(run, runs / 'sft') for run in folders]
    columns = list(rows[0])  # fails here if there are no runs, before results.csv is opened
    # The study's table is in git, at the top of the repository; any other folder, such as runs/smoke, keeps its own.
    out = Path('results.csv') if runs == Path('runs') else runs / 'results.csv'
    with open(out, 'w', newline='') as file:
        writer = csv.DictWriter(file, columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f'{out}: {len(rows)} runs\n')

    groups = defaultdict(list)
    for row in rows:
        if args.seeds is None or row['seed'] in args.seeds or row['method'] == 'sft':  # always show the reference
            groups[row['method'], row['k'], row['param']].append(row)
    widths = {name: max(len(name), 8) + 2 for name in columns[5:]}  # the numbers
    print(f"{'method':<12}{'k':<3}{'param':<17}{'seeds':<11}" + ''.join(f'{name:>{w}}' for name, w in widths.items()))
    for (method, k, param), group in groups.items():
        for label, function in ('mean', fmean), ('min', min), ('max', max):
            head = f'{method:<12}{k:<3}{param:<17}{len(group):<6}' if label == 'mean' else ' ' * 38
            if label == 'mean' or len(group) > 1:
                print(f'{head}{label:<5}' + ''.join(f'{function(row[name] for row in group):>{w}.3g}'
                                                    for name, w in widths.items()))


if __name__ == '__main__':
    main()
