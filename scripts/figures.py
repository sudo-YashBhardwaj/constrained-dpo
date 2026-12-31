"""Draw the figures from the finished runs in runs/, as PNG and PDF in figures/; skip those whose runs are missing."""
import json
from pathlib import Path
from statistics import fmean

import matplotlib.pyplot as plt
import numpy as np

INK = '#191919'  # text and reference lines
# Each method has one colour and marker in every figure; the colours stay distinct for colour-blind readers.
COLORS = {'dpo': '#e5383b', 'sft_penalty': '#f2a600', 'dpop': '#c77dff', 'avg': '#1f6fd6', 'cvar': '#00b894'}
MARKERS = dict(zip(COLORS, 'os^Dv'))
BARS = {'dpo_k4': 'dpo', 'sft_penalty_k4_w0.1': 'sft_penalty\nw = 0.1', 'sft_penalty_k4_w1': 'sft_penalty\nw = 1',
        'sft_penalty_k4_w10': 'sft_penalty\nw = 10', 'dpop_k4': 'dpop', 'avg_k4': 'avg', 'cvar_k4': 'cvar'}
SWEEP = {0: 'avg_k4', 0.02: 'avg_k4_eps0.02', 0.05: 'avg_k4_eps0.05', 0.1: 'avg_k4_eps0.1'}
POINTS = {'dpo_k4': ('dpo', 9, 9), 'sft_penalty_k4_w0.1': ('sft_penalty w = 0.1', 9, 9),
          'sft_penalty_k4_w1': ('sft_penalty w = 1', 9, 9), 'sft_penalty_k4_w10': ('sft_penalty w = 10', 9, 9),
          'dpop_k4': ('dpop', 9, 9), 'cvar_k4': ('cvar', -9, -9), 'avg_k4': ('avg eps = 0', 9, 9),
          'avg_k4_eps0.02': ('avg eps = 0.02', -9, -12), 'avg_k4_eps0.05': ('avg eps = 0.05', -9, -12),
          'avg_k4_eps0.1': ('avg eps = 0.1', -9, -12)}  # label and its shift from the point, in font points
BLUES = dict(zip(SWEEP.values(), ['#84b9f3', '#519ced', '#2370cd', '#0f4a96']))  # avg by eps, light to dark
MARKS = {'dpo_k4': 'dpo', 'sft_penalty_k4_w*': 'sft_penalty', 'dpop_k4': 'dpop', 'cvar_k4': 'cvar',
         **{name: f'avg eps = {eps}' for eps, name in SWEEP.items()}}
METHODS = ['dpo', 'avg', 'cvar']  # the ones shown in detail


def look(name):
    """The colour and the marker of a setting; avg gets a shade of blue for its eps."""
    method = name.split('_k4')[0]
    return BLUES.get(name, COLORS[method]), MARKERS[method]


def finished(pattern):
    """The evaluated runs that match a name pattern (eval.json is the last file a run writes)."""
    return [path.parent for path in sorted(Path('runs').glob(f'{pattern}/eval.json'))]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_eval(run):
    return json.loads((run / 'eval.json').read_text())


def scores(name, key):
    """One eval number of a setting, for each of its seeds."""
    return [read_eval(run)[key] for run in finished(f'{name}_s*')]


def spread(values):
    """The mean, and the distances to the min and the max in the form errorbar() takes."""
    mean = fmean(values)
    return mean, [[mean - min(values)], [max(values) - mean]]


def drops():
    """Histograms of the held-out drops, one panel per method, with all its seeds pooled."""
    D = {method: [row['D'] for run in finished(f'{method}_k4_s*') for row in read_jsonl(run / 'dev_pairs.jsonl')]
         for method in METHODS}
    values, width = sum(D.values(), []), 0.02
    # The bin edges are multiples of the width, so no bar straddles 0.
    bins = np.arange(np.floor(min(values) / width), np.ceil(max(values) / width) + 1) * width
    fig, axes = plt.subplots(len(D), sharex=True, figsize=(7.5, 5.5))
    for ax, (method, d) in zip(axes, D.items()):
        ax.hist(d, bins, weights=np.full(len(d), 100 / len(d)), color=COLORS[method],
                label=f'{method}: {fmean(x > 0 for x in d):.1%} displaced')
        ax.axvline(0, color=INK, linewidth=1)
        ax.legend(loc='upper right')
    axes[0].set_title('Drops on the held-out pairs (k = 4), all seeds pooled')
    fig.supylabel('Share of pairs (%), scales differ', fontsize='medium')
    axes[-1].set_xlabel('Drop D of the preferred answer (nats per token)')
    return fig


def training():
    """The mean drop and the multiplier over the optimizer steps, one thin line per seed."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    left.axhline(0, color=INK, linewidth=0.8)
    for method in METHODS:
        for i, run in enumerate(finished(f'{method}_k4_s*')):
            rows = read_jsonl(run / 'train.jsonl')
            steps, D_mean, lam = zip(*((row['step'], row['D_mean'], row['lam']) for row in rows))
            style = {'color': COLORS[method], 'linewidth': 1.4, 'label': None if i else method}
            left.plot(steps[9:], np.convolve(D_mean, np.ones(10) / 10, 'valid'), **style)
            if method != 'dpo':  # dpo has no multiplier
                right.plot(steps, lam, **style)
            if run.name == 'avg_k4_s0':
                right.annotate('avg, seed 0', (steps[-1], lam[-1]), xytext=(0, 6), textcoords='offset points', ha='right')
    left.set(title='Mean drop, 10-step moving average (k = 4)', xlabel='Optimizer step',
             ylabel='Mean drop D (nats per token)')
    right.set(title='Multiplier (k = 4)', xlabel='Optimizer step', ylabel='Multiplier λ')
    left.legend(loc='upper left', title='one line per seed')
    right.legend(loc='upper left', title='one line per seed')
    return fig


def accuracy():
    """GSM8K accuracy per method: the mean and the min-max range over seeds."""
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ticks = []
    for x, (name, label) in enumerate(BARS.items()):
        values = [100 * value for value in scores(name, 'accuracy')]
        mean, error = spread(values)
        ax.bar(x, mean, width=0.65, color=COLORS[name.split('_k4')[0]])
        if len(values) > 1:
            ax.errorbar(x, mean, error, color=INK, capsize=4, linewidth=1.2)
        ticks.append(f"{label}\n({len(values)} seed{'s' * (len(values) > 1)})")
    sft = 100 * read_eval(Path('runs/sft'))['accuracy']
    ax.axhline(sft, color=INK, linestyle='--', linewidth=1.2, label=f'SFT reference ({sft:.1f}%)')
    ax.set_xticks(range(len(ticks)), ticks)
    ax.grid(visible=False, axis='x')
    ax.set_ylim(0, 1.2 * ax.get_ylim()[1])  # room for the legend
    ax.set(title='GSM8K accuracy (k = 4), mean and min-max range over seeds', ylabel='Accuracy (%)')
    ax.legend(loc='upper right')
    return fig


def end_lam(run):
    """The multiplier at the end of training: its mean over the last 10% of the steps."""
    lam = [row['lam'] for row in read_jsonl(run / 'train.jsonl')]
    return fmean(lam[-max(1, round(0.1 * len(lam))):])


def price():
    """The avg runs against eps: the held-out mean drop they reach, and the DPO loss that goes with it."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in (left, 'D_mean'), (right, 'dev_dpo_loss'):
        means, errors = zip(*(spread(scores(name, key)) for name in SWEEP.values()))
        ax.plot(list(SWEEP), means, color=COLORS['avg'], alpha=0.5, zorder=1)
        for eps, mean, error, color in zip(SWEEP, means, errors, BLUES.values()):
            ax.errorbar(eps, mean, error, fmt='D', color=color, markersize=8, elinewidth=1.4, capsize=4,
                        label=None if eps else 'avg, mean and range over seeds')
        ax.set_xticks(list(SWEEP))
        ax.set_xlabel('Requested limit eps on the mean drop (nats per token)')
    left.axline((0, 0), slope=1, color=INK, linestyle='--', linewidth=1.2, label='y = eps')
    left.set(title='Mean drop reached (avg, k = 4)', ylabel='Held-out mean drop (nats per token)')
    left.legend(loc='upper left')
    right.set_yscale('log')
    for (eps, name), loss in zip(SWEEP.items(), means):
        lam = [end_lam(run) for run in finished(f'{name}_s*')]
        text = f'λ = {fmean(lam):.2f}' + (f'\n({min(lam):.2f} to {max(lam):.2f})' if len(lam) > 1 else '')
        right.annotate(text, (eps, loss), xytext=(8, 4), textcoords='offset points')
    right.set_xlim(-0.01, 0.14)  # room for the labels
    right.set(title='DPO loss, with λ over the last 10% of training', ylabel='Held-out DPO loss (nats)')
    return fig


def tradeoff():
    """Held-out DPO loss against the worst-10% drop: the mean over seeds of each setting, with min-max bars."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    means = {}
    for name, (label, x_shift, y_shift) in POINTS.items():
        (x, x_error), (y, y_error) = spread(scores(name, 'dev_dpo_loss')), spread(scores(name, 'cvar10'))
        means[name] = x, y
        color, marker = look(name)
        ax.errorbar(x, y, y_error, x_error, marker, color=color, markersize=9, elinewidth=1.4, capsize=4)
        ax.annotate(label, (x, y), xytext=(x_shift, y_shift), textcoords='offset points',
                    ha='left' if x_shift > 0 else 'right', va='center')
    penalty = [name for name in means if name.startswith('sft_penalty')]
    for method, names in ('sft_penalty', penalty), ('avg', SWEEP.values()):
        ax.plot(*zip(*(means[name] for name in names)), color=COLORS[method], alpha=0.5, zorder=1)
    ax.set(xscale='log', yscale='log', title='DPO loss against the worst drops (k = 4), mean and range over seeds',
           xlabel='Held-out DPO loss (nats)', ylabel='Mean of the worst 10% of held-out drops (nats per token)')
    return fig


def acc_vs_drop():
    """GSM8K accuracy against the held-out mean drop, one point per run."""
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for name, label in MARKS.items():
        color, marker = look(name)
        evals = [read_eval(run) for run in finished(f'{name}_s*')]
        ax.scatter([e['D_mean'] for e in evals], [100 * e['accuracy'] for e in evals], 75, marker=marker, label=label,
                   facecolor=(color, 0.55), edgecolor=color, linewidth=1.6)  # see-through, so overlapping runs show
    sft = 100 * read_eval(Path('runs/sft'))['accuracy']
    ax.axhline(sft, color=INK, linestyle='--', linewidth=1.2, zorder=1, label=f'SFT reference ({sft:.1f}%)')
    ax.set(xscale='log', xlim=(None, 1.5), title='GSM8K accuracy against the mean drop (k = 4), one point per run',
           xlabel='Held-out mean drop (nats per token)', ylabel='Accuracy (%)')
    ax.legend(loc='lower left')
    return fig


THREE = [f'{method}_k4_s*' for method in METHODS]
FIGURES = {drops: THREE, training: THREE, accuracy: ['sft', *(f'{name}_s*' for name in BARS)],
           price: [f'{name}_s*' for name in SWEEP.values()], tradeoff: [f'{name}_s*' for name in POINTS],
           acc_vs_drop: ['sft', *(f'{name}_s*' for name in MARKS)]}


def main():
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#c4c4c4',
                         'axes.grid': True, 'grid.color': '#ececec', 'axes.axisbelow': True, 'axes.titlesize': 11,
                         'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.titlepad': 10, 'text.color': INK,
                         'xtick.color': '#6b6b6b', 'ytick.color': '#6b6b6b', 'legend.frameon': False,
                         'figure.constrained_layout.use': True})
    Path('figures').mkdir(exist_ok=True)
    for figure, needed in FIGURES.items():
        missing = [pattern for pattern in needed if not finished(pattern)]
        if missing:
            print(f"skipped {figure.__name__}: no finished run for {', '.join(missing)}")
            continue
        fig = figure()
        for suffix, metadata in ('png', None), ('pdf', {'CreationDate': None}):  # no date, so a redraw changes nothing
            path = f'figures/{figure.__name__}.{suffix}'
            fig.savefig(path, dpi=200, metadata=metadata)
            print(path)


if __name__ == '__main__':
    main()
