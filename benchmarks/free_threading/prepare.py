"""Copy the current source and regressions for a disposable experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, required=True, help='Unused manifest path')
args = parser.parse_args()
if args.output.exists():
    parser.error('Choose an unused output manifest')
root = Path(__file__).resolve().parents[2]
base = Path(tempfile.mkdtemp(prefix='plotastro-ft-', dir='/private/tmp'))
for directory in ['plotastrodata', 'tests']:
    shutil.copytree(root/directory, base/directory,
                    ignore=shutil.ignore_patterns('__pycache__'))
shutil.copytree(root/'example_data', base/'example_data',
                ignore=shutil.ignore_patterns('output', 'output_expected'))
record = {'source_copy': str(base), 'source_sha256': {
    str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted((root/'plotastrodata').glob('*.py'))}}
args.output.write_text(json.dumps(record, indent=2)+'\n')
print(base)
