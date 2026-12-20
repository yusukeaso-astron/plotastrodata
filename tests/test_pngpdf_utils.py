"""Check composition imports and shared PNG/PDF layout."""
import subprocess
import sys
from pathlib import Path

import numpy as np

from plotastrodata.pngpdf_utils import concat_pdfs, concat_pngs


def test_png_imports(tmp_path):
    subprocess.run([sys.executable, '-c', """
import sys
from pathlib import Path
from plotastrodata.pngpdf_utils import concat_pngs
from PIL import Image

folder = Path(sys.argv[1])
with Image.new('RGB', (10, 8), 'red') as image:
    image.save(folder / 'input.png')
concat_pngs([folder / 'input.png'], folder / 'output.png', columns=1)
unexpected = {'pydantic', 'pypdf'} & sys.modules.keys()
assert not unexpected, unexpected
""", str(tmp_path)], cwd=Path(__file__).resolve().parents[1], check=True)


def test_composition_geometry(tmp_path):
    from PIL import Image
    from pypdf import PdfReader, PdfWriter

    png = tmp_path / 'input.png'
    pdf = tmp_path / 'input.pdf'
    with Image.new('RGB', (10, 8), 'red') as image:
        image.save(png)
    with PdfWriter() as writer:
        writer.add_blank_page(10, 8)
        writer.write(pdf)

    options = dict(columns=2, padding=2, scale_factors=[[np.longdouble(1.5), 1]])
    concat_pngs([png, png], tmp_path / 'grid.png', **options)
    concat_pdfs([pdf, pdf], tmp_path / 'grid.pdf', **options)
    with Image.open(tmp_path / 'grid.png') as grid:
        assert grid.size == (27, 12)
        assert grid.getpixel((15, 5)) == (255, 255, 255, 255)
        assert grid.getpixel((17, 5)) == (255, 0, 0, 255)
    with (tmp_path / 'grid.pdf').open('rb') as stream:
        page = PdfReader(stream).pages[0]
        assert (page.mediabox.width, page.mediabox.height) == (27, 12)
        assert len(page['/Resources']['/XObject']) == 2
