import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'example_data'


def run_example(workdir):
    lines = []
    is_animation = False
    for line in (ROOT / 'example.py').read_text(encoding='utf-8').splitlines():
        if '# Animation' in line:
            is_animation = True
        if is_animation and '####' in line:
            is_animation = False
        if not is_animation:
            line = line.replace('show=True', 'show=False')
            lines.append(line.replace('plt.show()', 'plt.close()'))

    script = workdir / 'example_temp.py'
    script.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    inputs = workdir / 'example_data'
    inputs.mkdir()
    for path in DATA.glob('*.fits'):
        shutil.copyfile(path, inputs / path.name)

    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (
        str(ROOT), env.get('PYTHONPATH'))))
    subprocess.run([sys.executable, str(script)], cwd=workdir,
                   env=env, check=True)


def images_are_close(img_path1, img_path2, tolerance=0):
    img1 = Image.open(img_path1).convert('RGB')
    img2 = Image.open(img_path2).convert('RGB')
    arr1 = np.array(img1, dtype=int)
    arr2 = np.array(img2, dtype=int)

    def hist(a):
        return np.histogram(a, bins=64, range=[0, 256], density=True)[0]

    hist1 = np.array([hist(arr1[:, :, i]) for i in range(3)])
    hist2 = np.array([hist(arr2[:, :, i]) for i in range(3)])
    ref_diff = np.sum(np.abs(hist1 - hist2), axis=1) * 256 / 64
    ref_diff = np.mean(ref_diff) * 100
    return ref_diff <= tolerance, float(ref_diff)


def test_filematch():
    expected = sorted((DATA / 'output_expected').glob('*.png'))
    assert expected, 'No reference images found'
    output = DATA / 'output'
    output.mkdir(exist_ok=True)
    mismatches = []
    with TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        run_example(workdir)
        for pattern in ('*.png', '*.html', '*.mp4'):
            for path in workdir.glob(pattern):
                shutil.copyfile(path, output / path.name)

        print('Image differences:')
        for reference in expected:
            actual = workdir / reference.name
            match, diff = images_are_close(actual, reference, tolerance=0.5)
            if not match:
                mismatches.append(reference.name)
            mark = '' if match else '    <-- Mismatch'
            print(f'{reference.stem}: {diff:.2f} %{mark}')
    assert not mismatches, mismatches


if __name__ == '__main__':
    test_filematch()
