"""Summarize archived timings and deterministic profiles."""
import io
import json
from pathlib import Path
import pstats
from statistics import median

here = Path(__file__).resolve().parent
raw = json.loads((here/'timings.json').read_text())
summary = []
for config in ['python312', 'python315']:
    for kind in ['analysis', 'analysis_tiled', 'plot_fits', 'plot_array', 'plot_selected']:
        rows = [r for r in raw['observations'] if r['config']==config and r['kind']==kind]
        first = [r['runs'][0]['workflow_s'] for r in rows]
        warm = [r['runs'][1]['workflow_s'] for r in rows]
        stage_summary = []
        for stage in rows[0]['runs'][1]['stages']:
            name = stage['stage']
            elapsed = [next(s['seconds'] for s in r['runs'][1]['stages'] if s['stage']==name) for r in rows]
            peaks = [max((s['rss_bytes'] for s in r['rss_samples']
                          if s['call']==1 and s['stage']==name),default=0) for r in rows]
            stage_summary.append(dict(stage=name, median_s=median(elapsed),
                                      sampled_warm_peak_rss_bytes=median(peaks)))
        row = dict(config=config,kind=kind,first_s=median(first),warm_s=median(warm),
                   warm_range_s=[min(warm),max(warm)],
                   process_hwm_bytes=median(r['peak_rss_bytes'] for r in rows),
                   first_workflow_hwm_bytes=median(max(s['hwm_after_bytes'] for s in r['runs'][0]['stages']) for r in rows),
                   imports_s=median(next(e['seconds'] for e in r['events'] if e.get('event')=='end' and e['stage']=='imports') for r in rows),
                   stages=stage_summary)
        preload = [e['seconds'] for r in rows for e in r['events'] if e.get('event')=='end' and e['stage']=='preload']
        if preload:
            row['preload_s']=median(preload)
        summary.append(row)
        print(config,kind,'first/warm',round(row['first_s'],3),round(row['warm_s'],3),
              'range',*[round(t,3) for t in row['warm_range_s']],
              'first/process MiB',round(row['first_workflow_hwm_bytes']/2**20),round(row['process_hwm_bytes']/2**20))
(here/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for file in sorted(here.glob('*.prof')):
    output = io.StringIO()
    stats = pstats.Stats(str(file),stream=output)
    stats.strip_dirs().sort_stats('cumulative').print_stats(45)
    stats.sort_stats('tottime').print_stats(35)
    file.with_suffix('.txt').write_text(output.getvalue())
