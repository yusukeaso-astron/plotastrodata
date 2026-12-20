"""Check coordinate helpers with and without Astropy imports."""
import subprocess
import sys
from pathlib import Path
from typing import get_args, get_type_hints

import numpy as np

from plotastrodata import coord_utils as coords


def test_relative_coordinates_and_labels_without_astropy():
    subprocess.run([sys.executable, '-c', """
import sys
import numpy as np
from plotastrodata import coord_utils as c

x, y = [2., -2.], [-4., 4.]
xy = c.rel2abs(0.25, 0.75, x, y)
np.testing.assert_array_equal(xy, [1., 2.])
np.testing.assert_array_equal(c.abs2rel(*xy, x, y), [0.25, 0.75])
center = '04h04m43s 26d18m55s'
assert c.get_sec(center, 'ra') == '43'
assert c.get_min(center, 'dec') == '18'
assert c.get_hmdm(center, 'ra') == '04h04m'
assert c._getframe('ICRS ' + center) == (center, 'icrs', 'ICRS')
assert 'astropy' not in sys.modules
"""], cwd=Path(__file__).resolve().parents[1], check=True)


def test_sky_frames_and_annotations():
    from astropy.coordinates import FK4, FK5, BaseCoordinateFrame

    assert get_type_hints(coords._updateframe)['return'] == str | FK4 | FK5
    frame_type = get_args(get_type_hints(coords._getframe)['return'])[1]
    assert frame_type == str | BaseCoordinateFrame | None
    for prefix, expected in [('B1950', FK4), ('J2000', FK5)]:
        center = prefix + ' 04h04m43s 26d18m55s'
        _, frame, name = coords._getframe(center, as_frame=True)
        assert isinstance(frame, expected)
        assert name == prefix
        offsets = np.array([[0., 0.01], [0., -0.02]])
        sky = coords.xy2coord(offsets, center)
        np.testing.assert_allclose(coords.coord2xy(sky, center), offsets, atol=1e-7)
