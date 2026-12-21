"""Probe binary-wheel resolution for the baseline dependency versions."""
import argparse
import json
import os
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('python')
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--latest-missing', action='store_true',
                    help='Check unpinned Astropy/scikit-image resolution too')
args = parser.parse_args()
if args.output.exists():
    parser.error('Choose an unused output path')
versions = {'astropy': '8.0.3', 'corner': '2.3.0', 'dynesty': '3.2.0',
            'emcee': '3.1.6', 'matplotlib': '3.11.2', 'numpy': '2.5.5',
            'pillow': '13.0.0', 'plotly': '7.2.0', 'ptemcee': '1.0.0',
            'pydantic': '2.14.4', 'pypdf': '7.4.2', 'scikit-image': '0.26.0',
            'scipy': '1.18.1', 'tqdm': '4.70.2'}
if args.latest_missing:
    versions = {'astropy': None, 'scikit-image': None}
rows = []
for package, version in versions.items():
    command = ['uv', 'pip', 'install', '--python', args.python, '--dry-run',
               '--only-binary', ':all:',
               f'{package}=={version}' if version is not None else package]
    result = subprocess.run(command, env=dict(os.environ, UV_CACHE_DIR='/private/tmp/plotastro-uv'),
                            capture_output=True, text=True, timeout=60)
    rows.append(dict(package=package, version=version, returncode=result.returncode,
                     log=result.stdout + result.stderr, command=command))
    args.output.write_text(json.dumps(rows, indent=2)+'\n')
    print(package, result.returncode, flush=True)
