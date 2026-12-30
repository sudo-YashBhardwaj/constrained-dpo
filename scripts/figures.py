"""Draw the figures from the finished runs in runs/, as PNG and PDF in figures/; skip those whose runs are missing."""
import json
from pathlib import Path
from statistics import fmean

import matplotlib.pyplot as plt
import numpy as np

GREY, ACCENT, INK = '#8c8c8c', '#257de0', '#191919'  # baselines, constrained methods, text and reference lines
STYLES = {'dpo': (GREY, '-'), 'avg': (ACCENT, '-'), 'cvar': (ACCENT, '--')}
BARS = {'dpo_k4': 'dpo', 'sft_penalty_k4_w0.1': 'sft_penalty\nw = 0.1', 'sft_penalty_k4_w1': 'sft_penalty\nw = 1',
        'sft_penalty_k4_w10': 'sft_penalty\nw = 10', 'dpop_k4': 'dpop', 'avg_k4': 'avg', 'cvar_k4': 'cvar'}
SWEEP = {0: 'avg_k4_s0', 0.02: 'avg_k4_eps0.02_s0', 0.05: 'avg_k4_eps0.05_s0', 0.1: 'avg_k4_eps0.1_s0'}


def finished(pattern):
    """The evaluated runs that match a name pattern (eval.json is the last file a run writes)."""
    return [path.parent for path in sorted(Path('runs').glob(f'{pattern}/eval.json'))]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_eval(run):
    return json.loads((run / 'eval.json').read_text())


def drops():
    """Histograms of the held-out drops, one panel per method."""
    D = {method: [row['D'] for row in read_jsonl(Path(f'runs/{method}_k4_s0/dev_pairs.jsonl'))] for method in STYLES}
    values, width = sum(D.values(), []), 0.02
    # The bin edges are multiples of the width, so no bar straddles 0.
    bins = np.arange(np.floor(min(values) / width), np.ceil(max(values) / width) + 1) * width
    fig, axes = plt.subplots(len(D), sharex=True, figsize=(6.5, 5))
    for ax, (method, d) in zip(axes, D.items()):
        ax.hist(d, bins, weights=np.full(len(d), 100 / len(d)), color=STYLES[method][0],
                label=f'{method}: {fmean(x > 0 for x in d):.1%} displaced')
        ax.axvline(0, color=INK, linewidth=1)
        ax.legend(loc='upper right')
    axes[0].set_title('Drops on the held-out pairs (k = 4, seed 0)')
    fig.supylabel('Share of pairs (%), scales differ', fontsize='medium')
    axes[-1].set_xlabel('Drop D of the preferred answer (nats per token)')
    return fig


def training():
    """The mean drop and the multiplier over the optimizer steps."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    left.axhline(0, color=INK, linewidth=0.8)
    for method, (color, line) in STYLES.items():
        rows = read_jsonl(Path(f'runs/{method}_k4_s0/train.jsonl'))
        steps, D_mean, lam = zip(*((row['step'], row['D_mean'], row['lam']) for row in rows))
        left.plot(steps, D_mean, color=color, linewidth=0.8, alpha=0.3)
        left.plot(steps[9:], np.convolve(D_mean, np.ones(10) / 10, 'valid'), line, color=color, label=method)
        if method != 'dpo':
            right.plot(steps, lam, line, color=color, label=method)
    left.set(title='Mean drop, 10-step moving average (k = 4, seed 0)', xlabel='Optimizer step',
             ylabel='Mean drop D (nats per token)')
    right.set(title='Multiplier (k = 4, seed 0)', xlabel='Optimizer step', ylabel='Multiplier λ')
    left.legend(loc='upper left')
    right.legend(loc='upper left')
    return fig


def accuracy():
    """GSM8K accuracy per method: the mean and the min-max range over seeds."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ticks = []
    for x, (name, label) in enumerate(BARS.items()):
        scores = [100 * read_eval(run)['accuracy'] for run in finished(f'{name}_s*')]
        mean = fmean(scores)
        ax.bar(x, mean, width=0.6, color=ACCENT if name in ('avg_k4', 'cvar_k4') else GREY)
        if len(scores) > 1:
            ax.errorbar(x, mean, [[mean - min(scores)], [max(scores) - mean]], color=INK, capsize=4, linewidth=1.2)
        ticks.append(f"{label}\n({len(scores)} seed{'s' * (len(scores) > 1)})")
    sft = 100 * read_eval(Path('runs/sft'))['accuracy']
    ax.axhline(sft, color=INK, linestyle='--', linewidth=1.2, label=f'SFT reference ({sft:.1f}%)')
    ax.set_xticks(range(len(ticks)), ticks)
    ax.grid(visible=False, axis='x')
    ax.set_ylim(0, 1.2 * ax.get_ylim()[1])  # room for the legend
    ax.set(title='GSM8K accuracy (k = 4), mean and min-max range over seeds', ylabel='Accuracy (%)')
    ax.legend(loc='upper right')
    return fig


def price():
    """Held-out DPO loss against the limit eps, with the final multiplier beside each point."""
    fig, ax = plt.subplots(figsize=(6, 4))
    loss = [read_eval(Path('runs') / name)['dev_dpo_loss'] for name in SWEEP.values()]
    ax.plot(list(SWEEP), loss, 'o-', color=ACCENT, markersize=7)
    for (eps, name), y in zip(SWEEP.items(), loss):
        lam = [row['lam'] for row in read_jsonl(Path('runs') / name / 'train.jsonl')]
        final = fmean(lam[-max(1, round(0.1 * len(lam))):])
        ax.annotate(f'λ = {final:.2g}', (eps, y), xytext=(7, 7), textcoords='offset points', color=INK)
    ax.margins(x=0.15, y=0.15)
    ax.set(title='Price of the constraint (avg, k = 4, seed 0)', ylabel='Held-out DPO loss (nats)',
           xlabel='Limit eps on the mean drop (nats per token)')
    return fig


FIGURES = {drops: [f'{method}_k4_s0' for method in STYLES], training: [f'{method}_k4_s0' for method in STYLES],
           accuracy: ['sft', *(f'{name}_s*' for name in BARS)], price: list(SWEEP.values())}


def main():
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e7e7e7',
                         'axes.axisbelow': True, 'legend.frameon': False, 'figure.constrained_layout.use': True})
    Path('figures').mkdir(exist_ok=True)
    for figure, needed in FIGURES.items():
        missing = [pattern for pattern in needed if not finished(pattern)]
        if missing:
            print(f"skipped {figure.__name__}: no finished run for {', '.join(missing)}")
            continue
        fig = figure()
        for suffix in ('png', 'pdf'):
            path = f'figures/{figure.__name__}.{suffix}'
            fig.savefig(path, dpi=200)
            print(path)


if __name__ == '__main__':
    main()
