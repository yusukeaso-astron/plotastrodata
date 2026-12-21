"""Read archived observations; do not execute or overwrite benchmarks."""
import json
from pathlib import Path
import statistics as stats

here = Path(__file__).resolve().parent
record = json.loads((here / 'results.json').read_text())
for mode in ['import', 'fits', 'attributes', 'aliases', 'validation']:
    print(mode)
    rows = [r for r in record['observations'] if r['mode'] == mode]
    for version in dict.fromkeys(r['python'] for r in rows):
        for variant in dict.fromkeys(r['variant'] for r in rows):
            selected = [r for r in rows if r['python'] == version and r['variant'] == variant]
            warm = [t for r in selected for t in r.get('warm_s', [])]
            print(version, variant,
                  'import ms', round(stats.median(r['import_s'] for r in selected)*1000, 3),
                  'warm ms', round(stats.median(warm)*1000, 4) if warm else '-',
                  'RSS MiB', round(stats.median(r['peak_rss_bytes'] for r in selected)/2**20, 1))
print('Additional typing startup samples')
rows = json.loads((here / 'typing_refinement.json').read_text())
for version in dict.fromkeys(r['python'] for r in rows):
    for variant in dict.fromkeys(r['variant'] for r in rows):
        selected = [r for r in rows if r['python'] == version and r['variant'] == variant]
        times = [r['import_s'] * 1000 for r in selected]
        print(version, variant, 'median/min/max ms',
              *[round(f(times), 3) for f in [stats.median, min, max]],
              'warm validation ms', round(stats.median(
                  t for r in selected for t in r['warm_s'])*1000, 4))
