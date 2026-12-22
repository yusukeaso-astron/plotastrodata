"""Resolve expensive annotation types only when runtime tools request them."""
from typing import TYPE_CHECKING

__all__ = ["FK4", "FK5", "RGI", "BaseCoordinateFrame",
           "Figure", "Axes", "Header", "AstroData"]

if TYPE_CHECKING:
    from astropy.coordinates import FK4, FK5, BaseCoordinateFrame
    from astropy.io.fits import Header
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from scipy.interpolate import RegularGridInterpolator as RGI

    from plotastrodata.analysis_utils import AstroData


def __getattr__(name: str) -> type:
    if name == 'AstroData':
        from plotastrodata.analysis_utils import AstroData

        return AstroData
    if name in ('FK4', 'FK5', 'BaseCoordinateFrame'):
        from astropy import coordinates

        return getattr(coordinates, name)
    if name == 'Header':
        from astropy.io.fits import Header

        return Header
    if name == 'Axes':
        from matplotlib.axes import Axes

        return Axes
    if name == 'Figure':
        from matplotlib.figure import Figure

        return Figure
    if name == 'RGI':
        from scipy.interpolate import RegularGridInterpolator

        return RegularGridInterpolator
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
