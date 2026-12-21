"""Summarize either the original study or subsequent chunking measurements."""
import argparse
import json
from pathlib import Path
import statistics

parser = argparse.ArgumentParser()
parser.add_argument('results', nargs='?', type=Path,
                    default=Path('benchmarks/results.json'))
rows = json.loads(parser.parse_args().results.read_text())
for shape in dict.fromkeys(str(r.get('shape', 'unspecified')) for r in rows):
    for kind in dict.fromkeys(r['kind'] for r in rows):
        for version in dict.fromkeys(r['python'] for r in rows):
            selected = [r for r in rows if r['kind'] == kind
                        and r['python'] == version
                        and str(r.get('shape', 'unspecified')) == shape]
            if not selected:
                continue
            metric = 'import_s' if kind.startswith('import:') else 'first_s'
            warm = [v for r in selected for v in r.get('warm_s', [])]
            print(shape, kind, version,
                  'first/import ms', round(statistics.median(
                      r[metric] for r in selected) * 1000, 3),
                  'warm ms', round(statistics.median(warm) * 1000, 3) if warm else '-',
                  'RSS MiB', round(statistics.median(
                      r['peak_rss_bytes'] for r in selected) / 2**20, 1))
