"""Render timing and process-memory comparisons from archived measurements."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
summary = json.loads((here/'summary.json').read_text())
fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
for column, (kinds, labels, title) in enumerate([
    (['analysis', 'analysis_tiled'], ['Baseline', 'Tiled moments'], 'Large-cube analysis'),
    (['plot_fits', 'plot_array', 'plot_selected'], ['FITS layers', 'Full array', 'Selected channels'], '16-panel channel map')]):
    ax, mem = axes[0, column], axes[1, column]
    x = np.arange(len(kinds))
    for offset, config, label, color in [(-.19,'python312','Python 3.12','#457b9d'),
                                        (.19,'python315','Python 3.15','#e07a5f')]:
        rows = [next(r for r in summary if r['kind']==kind and r['config']==config) for kind in kinds]
        values = [r['warm_s'] for r in rows]
        errors = [[v-r['warm_range_s'][0] for r,v in zip(rows, values)],
                  [r['warm_range_s'][1]-v for r,v in zip(rows, values)]]
        bars = ax.bar(x+offset, values, .36, color=color, label=label, yerr=errors,capsize=3)
        ax.bar_label(bars,fmt='%.3f',padding=4,fontsize=9)
        bars = mem.bar(x+offset, [r['process_hwm_bytes']/2**20 for r in rows],.36,color=color)
        mem.bar_label(bars,fmt='%.0f',padding=4,fontsize=9)
    ax.set(title=title, ylabel='Seconds per warm workflow (lower is better)')
    mem.set(ylabel='Two-call process peak RSS (MiB)')
    for a in [ax,mem]:
        a.set(xticks=x,xticklabels=labels)
        a.set_ylim(0,a.get_ylim()[1]*1.15)
        a.spines[['top','right']].set_visible(False)
axes[0,0].legend()
fig.suptitle('128 × 384 × 384 float64 cube (144 MiB)\nMedians of 3 fresh processes; whiskers show warm timing ranges',fontsize=13)
fig.savefig(here/'comparison.png',dpi=170)
fig.savefig(here/'comparison.svg')
