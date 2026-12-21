"""Render the archived full-result timing comparison."""
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
rows = json.loads((here/'matrix.json').read_text())['observations']
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
for ax, sampler in zip(axes, ['emcee', 'ptemcee']):
    x = np.arange(3)
    for offset, config, label, color in [(-.18, 'python312', 'Python 3.12', '#457b9d'),
                                        (.18, 'python315t', 'Python 3.15 FT', '#e07a5f')]:
        values, lows, highs = [], [], []
        for backend in ['serial', 'thread', 'process']:
            times = [t*1000 for r in rows if r['config'] == config and
                     r['sampler'] == sampler and r['backend'] == backend and r['keep_samples']
                     for t in r['calls_s'][1:]]
            value = median(times)
            values.append(value)
            lows.append(value-min(times))
            highs.append(max(times)-value)
        bars = ax.bar(x+offset, values, .34, label=label, color=color,
                      yerr=[lows, highs], capsize=3)
        ax.bar_label(bars, fmt='%.0f', padding=5, fontsize=9)
    ax.set(xticks=x, xticklabels=['Serial', '4 threads', '4 processes'],
           title=sampler, ylabel='Milliseconds per batch (lower is better)')
    ax.set_ylim(0, ax.get_ylim()[1]*1.13)
    ax.spines[['top', 'right']].set_visible(False)
axes[0].legend()
fig.suptitle('MCMCBatch: 8 fits × 256 steps, reused pools, full results\nMedian of 6 warm calls; whiskers show observed range', fontsize=12)
fig.savefig(here/'warm_backends.png', dpi=170)
fig.savefig(here/'warm_backends.svg')
