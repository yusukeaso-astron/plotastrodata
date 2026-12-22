"""Generate a deterministic large FITS cube in the isolated source folder."""
import hashlib
import json
from pathlib import Path

import numpy as np
from astropy.io import fits

here = Path(__file__).resolve().parent
manifest = json.loads((here/'source.json').read_text())
folder = Path(manifest['source_copy'])/'workflow_data'
folder.mkdir(exist_ok=True)
path = folder/'large.fits'
if path.exists():
    raise SystemExit('Refusing to overwrite fixture')
shape = (128, 384, 384)
v = np.arange(shape[0])*.1 - 6.35 + .017
axis = (np.arange(384)-191.5)*.02
y, x = np.meshgrid(axis, axis, indexing='ij')
amplitude = .8*np.exp(-.5*((x/1.5)**2+(y/1.1)**2))
center = .5*x - .2*y
rng = np.random.default_rng(20261221)
cube = np.empty(shape, dtype=np.float64)
for i in range(shape[0]):
    cube[i] = amplitude*np.exp(-.5*((v[i]-center)/1.15)**2)
    cube[i] += rng.normal(0, .02, shape[1:])
    cube[i, :2] = np.nan
cube[:, 120:124, 160:164] = np.nan
header = fits.Header()
for n, ctype, unit, delta, value, ref in [
    (1,'RA---TAN','deg',-.02/3600,60.,192.5),
    (2,'DEC--TAN','deg',.02/3600,25.,192.5),
    (3,'VRAD','m/s',100.,v[0]*1000,1.)]:
    for key, val in [('CTYPE',ctype),('CUNIT',unit),('CDELT',delta),
                     ('CRVAL',value),('CRPIX',ref)]:
        header[f'{key}{n}'] = val
header.update(BMAJ=.2/3600, BMIN=.15/3600, BPA=35.,
              BUNIT='Jy/beam', RESTFRQ=230e9, RADESYS='ICRS')
fits.writeto(path, cube, header)
record = dict(path=str(path), shape=shape, dtype=str(cube.dtype),
              array_bytes=cube.nbytes, seed=20261221,
              sha256=hashlib.sha256(path.read_bytes()).hexdigest())
(here/'fixture.json').write_text(json.dumps(record, indent=2)+'\n')
print(path)
