"""Create a standalone plot of steady-state MCMC batch speedups."""
import json
from pathlib import Path
import statistics

import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
rows = json.loads((here/'matrix.json').read_text())['observations']
configs = ['python312', 'python315t_gil', 'python315t']
labels = ['Python 3.12', '3.15t: GIL on', '3.15t: GIL off']
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout='constrained')
for axis, sampler in zip(axes, ['emcee', 'ptemcee']):
    serial = {config: statistics.median(t for r in rows if r['config'] == config
              and r['sampler'] == sampler and r['backend'] == 'serial' for t in r['warm_s'])
              for config in configs}
    for offset, backend, color, label in [(-.18, 'threads', '#3274a1', '4 threads'),
                                          (.18, 'processes', '#e1812c', '4 spawned processes')]:
        speedups = []
        for config in configs:
            time = statistics.median(t for r in rows if r['config'] == config
                                     and r['sampler'] == sampler and r['backend'] == backend
                                     and r['workers'] == 4 for t in r['warm_s'])
            speedups.append(serial[config]/time)
        bars = axis.bar(np.arange(3)+offset, speedups, width=.34, color=color, label=label)
        axis.bar_label(bars, labels=[f'{v:.2f}×' for v in speedups], padding=3, fontsize=9)
    axis.axhline(1, color='.5', linestyle='--', linewidth=1)
    axis.set_xticks(np.arange(3), labels, fontsize=9)
    axis.set_title('emcee' if sampler == 'emcee' else 'ptemcee (3 temperatures)')
    axis.set_ylim(0, 4.4)
    axis.spines[['top', 'right']].set_visible(False)
axes[0].set_ylabel('Speedup over serial in the same runtime')
fig.legend(*axes[1].get_legend_handles_labels(), loc='outside lower center',
           ncol=2, frameon=False, fontsize=9)
fig.suptitle('Refactored MCMC: 8 independent fits, 256 steps, 12 walkers', fontsize=12)
fig.savefig(here/'speedup.svg')
fig.savefig(here/'speedup.png', dpi=160)
plt.close(fig)
