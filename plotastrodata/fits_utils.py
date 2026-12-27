import numbers
import weakref
from typing import Any, Callable

import numpy as np
from astropy import units
from astropy.io import fits

from plotastrodata import const_utils as cu
from plotastrodata._type_utils import (
    FloatInput,
    FloatScalar,
    PathInput,
    _normalize_float,
)
from plotastrodata._validation_utils import (
    _is_positive_real_scalar,
    _require_positive_real_scalar,
)
from plotastrodata.coord_utils import coord2xy, xy2coord
from plotastrodata.grid_utils import RGIxy, trim
from plotastrodata.matrix_utils import dot2d
from plotastrodata.noise_utils import estimate_rms


def isdeg(s: Any) -> bool:
    """Whether the given string means degree.

    Args:
        s (str): The string to be checked.

    Returns:
        bool: Whether the given string means degree.
    """
    if isinstance(s, str):
        return s.strip() in ['deg', 'DEG', 'Deg',
                             'degree', 'DEGREE', 'Degree']
    else:
        return False


def _jy2k_metadata(header: fits.Header | dict[str, Any] | None,
                   bmaj: FloatInput | None,
                   bmin: FloatInput | None,
                   restfreq: FloatInput | None
                   ) -> tuple[FloatInput | None,
                              FloatInput | None,
                              FloatInput | None]:
    """Resolve beam sizes in arcsec and frequency in Hz without narrowing.

    Header beam/pixel metadata overrides supplied sizes. RESTFRQ overrides
    RESTFREQ, and an explicit restfreq overrides either header frequency.
    """
    freq = None
    if header is not None:
        if 'BMAJ' in header and 'BMIN' in header:
            bmaj, bmin = header['BMAJ'] * 3600, header['BMIN'] * 3600
        elif 'CDELT1' in header and 'CUNIT1' in header:
            print('Use CDELT1^2 for Tb conversion.')
            todiameter = np.sqrt(4 * np.log(2) / np.pi) * 3600
            bmaj = bmin = np.abs(header['CDELT1']) * todiameter
            if header['CUNIT1'] == 'arcsec':
                bmaj, bmin = bmaj / 3600, bmin / 3600
        if 'RESTFRQ' in header:
            freq = header['RESTFRQ']
        elif 'RESTFREQ' in header:
            freq = header['RESTFREQ']
    if restfreq is not None:
        freq = restfreq
    return bmaj, bmin, freq


def Jy2K(header: fits.Header | dict[str, Any] | None = None,
         bmaj: FloatInput | None = None,
         bmin: FloatInput | None = None,
         restfreq: FloatInput | None = None
         ) -> FloatScalar:
    """Calculate a conversion factor in the unit of K/Jy.

    Complete header beam sizes override bmaj/bmin; otherwise pixel-size
    metadata can supply a fallback beam area. An explicit restfreq overrides
    header frequencies; RESTFRQ takes precedence over RESTFREQ in the header.
    Resolved beam sizes and frequency must be finite positive real scalars;
    booleans, complex values, and arrays (including 0D) are rejected.

    Args:
        header (optional): astropy.io.fits.open('a.fits')[0].header.
            Defaults to None.
        bmaj (float, optional): Beam major axis in arcsec. Defaults to
            None.
        bmin (float, optional): Beam minor axis in arcsec. Defaults to
            None.
        restfreq (float, optional): Rest frequency in Hz. Defaults to
            None.

    Returns:
        float or np.longdouble: Conversion factor in K/Jy. Ordinary
        scalars are Python floats; extended-precision results are preserved.
    """
    bmaj, bmin, freq = _jy2k_metadata(header, bmaj, bmin, restfreq)
    if freq is None:
        raise ValueError('Brightness-temperature conversion requires restfreq'
                         ' or a RESTFREQ/RESTFRQ header value.')
    _require_positive_real_scalar(freq, 'restfreq')
    if not _is_positive_real_scalar(bmaj) or not _is_positive_real_scalar(bmin):
        raise ValueError('Brightness-temperature conversion requires finite,'
                         ' positive bmaj and bmin values'
                         ' or equivalent FITS header metadata.')
    omega = bmaj * bmin * units.arcsec**2 * np.pi / 4. / np.log(2.)
    equiv = units.brightness_temperature(freq * units.Hz, beam_area=omega)
    T = (1 * units.Jy / units.beam).to(units.K, equivalencies=equiv)
    return _normalize_float(T.value)


class FitsData:
    """Read FITS metadata, beam parameters and image data on demand.

    Header and center lookups require only the primary header. Beam requests
    check for a BEAMS table without loading image pixels. Data requests
    load the primary image without reading a beam table.

    The first read opens one shared HDUList. Using ``with`` is optional.
    Call ``close()`` yourself or let garbage collection close the HDUList
    when the instance is collected. When processing many files,
    ``with FitsData(path) as fd:`` closes each HDUList promptly on block
    exit, even if a read raises an exception.

    Args:
        fitsimage (str or os.PathLike): Input FITS file name.
    """
    def __init__(self, fitsimage: PathInput) -> None:
        self.fitsimage = fitsimage
        self._beam_checked = False
        self._hdul: fits.HDUList | None = None

    def _get_hdul(self) -> fits.HDUList:
        if self._hdul is None:
            hdul = fits.open(self.fitsimage, lazy_load_hdus=True)
            # The callback must not retain this FitsData instance.
            self._finalizer = weakref.finalize(self, hdul.close)
            self._hdul = hdul
        return self._hdul

    def close(self) -> None:
        """Close the file and release cached HDUs and image pixels.

        Repeated calls are safe. Previously returned arrays remain usable
        and may keep a memory mapping alive until they are released.
        Metadata stays cached. A later file access reopens the file.
        """
        if self._hdul is not None:
            self._hdul = None
            self.__dict__.pop('hdu', None)
            self.__dict__.pop('data', None)
            self._finalizer()

    def __enter__(self) -> 'FitsData':
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def gen_hdu(self) -> None:
        """Access the primary HDU without reading pixels or beam extensions."""
        self.hdu = self._get_hdul()[0]
        if hasattr(self, 'header') and self.hdu.header is not self.header:
            # Preserve header edits when reopening after close().
            self.hdu.header = self.header

    def gen_header(self) -> None:
        """Cache the primary header without reading pixels or beam tables."""
        self.header = self._get_hdul()[0].header

    def get_header(self, key: str | None = None) -> Any:
        """Output the entire header or a value when a key is given.

        Args:
            key (str, optional): Key name of the FITS header. Defaults
                to None.

        Returns:
            fits.Header or Any: The entire Header, the requested header
            value, or None when the key is missing.
        """
        if not hasattr(self, 'header'):
            self.gen_header()
        if key is None:
            return self.header
        if key in self.header:
            return self.header[key]
        print(f'{key} is not in the header.')
        return None

    def _read_beam_table(self) -> None:
        """Cache the beam nearest the median area, or use the primary header."""
        hdus = self._get_hdul()
        if not hasattr(self, 'header'):
            self.header = hdus[0].header
        if 'BEAMS' in hdus:
            print('Beam table found in HDU list. Use median beam.')
            b = hdus['BEAMS'].data
            area = b['BMAJ'] * b['BMIN']
            i = np.nanargmin(np.abs(area - np.nanmedian(area)))
            self.hdubeam = tuple(_normalize_float(b[k][i])
                                 for k in ('BMAJ', 'BMIN', 'BPA'))
        self._beam_checked = True

    def gen_beam(self, dist: float = 1.) -> None:
        """Generate beam parameters from the BEAMS table or primary header.

        The first beam request checks for a BEAMS extension. If present,
        use the row whose beam area is closest to the median.

        Args:
            dist (float, optional): bmaj and bmin are multiplied by
                dist. Defaults to 1..
        """
        if not self._beam_checked:
            self._read_beam_table()
        if hasattr(self, 'hdubeam'):
            bmaj, bmin, bpa = self.hdubeam
            bmaj = bmaj * dist
            bmin = bmin * dist
        else:
            bmaj = self.get_header('BMAJ')
            bmin = self.get_header('BMIN')
            bpa = self.get_header('BPA')
            if bmaj is not None:
                bmaj = bmaj * 3600 * dist
            if bmin is not None:
                bmin = bmin * 3600 * dist
        self.bmaj = None if bmaj is None else _normalize_float(bmaj)
        self.bmin = None if bmin is None else _normalize_float(bmin)
        self.bpa = None if bpa is None else _normalize_float(bpa)

    def get_beam(self, dist: float = 1.) -> np.ndarray:
        """Output the beam array of [bmaj, bmin, bpa].

        Args:
            dist (float, optional): bmaj and bmin are multiplied by
                dist. Defaults to 1..

        Returns:
            np.ndarray: [bmaj, bmin, bpa].
        """
        if not hasattr(self, 'bmaj'):
            self.gen_beam(dist)
        return np.array([self.bmaj, self.bmin, self.bpa])

    def get_center(self) -> str | None:
        """Output the central coordinates as text.

        Returns:
            str or None: The central coordinates, or None when the
            first two axes are not R.A./Dec. in degrees. LINEAR axes
            describe offsets and do not define a sky center.
        """
        h = self.get_header()
        ctypes = [str(h.get(f'CTYPE{i}', '')).strip().upper().split('-')[0]
                  for i in (1, 2)]
        if ctypes != ['RA', 'DEC']:
            print('The first two FITS axes are not R.A./Dec.; center is ignored.')
            return None
        cunit1 = self.get_header('CUNIT1')
        cunit2 = self.get_header('CUNIT2')
        if not (isdeg(cunit1) and isdeg(cunit2)):
            print(f'CUNIT1=\'{cunit1}\' and CUNIT2=\'{cunit2}\'.'
                  ' \'center\' is ignored.')
            return None
        ra_deg = self.get_header('CRVAL1')
        dec_deg = self.get_header('CRVAL2')
        radesys = self.get_header('RADESYS')
        a = xy2coord([ra_deg, dec_deg])
        if radesys is not None:
            a = f'{radesys} {a}'
        return a

    def gen_data(self, Tb: bool = False, log: bool = False,
                 drop: bool = True,
                 restfreq: FloatInput | None = None
                 ) -> None:
        """Generate data, which may be brightness temperature.

        Each call starts from the primary HDU data. Temperature and log
        conversions leave that source array unchanged. Temperature conversion
        promotes integer data to floating point using NumPy's dtype rules.

        Args:
            Tb (bool, optional): True means the data are brightness
                temperatures. Defaults to False.
            log (bool, optional): True means the data are after taking
                the logarithm to the base 10. Defaults to False.
            drop (bool, optional): True means the data are after using
                np.squeeze. Defaults to True.
            restfreq (float, optional): Rest frequency for calculating
                the brightness temperature. Defaults to None.

        Raises:
            ValueError: If the primary HDU contains no data.
        """
        self.data = None
        if not hasattr(self, 'hdu'):
            self.gen_hdu()
        h, d = self.hdu.header, self.hdu.data
        if d is None:
            raise ValueError(f'Primary HDU in {self.fitsimage!s}'
                             ' contains no data.')
        if drop:
            d = np.squeeze(d)
        if Tb:
            d = d * Jy2K(header=h, restfreq=restfreq)  # *= changes self.hdu.data.
        if log:
            d = np.log10(d.clip(np.min(d[d > 0]), None))
        self.data = d

    def get_data(self, **kwargs: Any) -> np.ndarray:
        """Output data. This method can take the arguments of
        gen_data().

        Arguments are used only when data have not yet been generated.
        Call gen_data() explicitly to regenerate data with different options.

        Returns:
            np.ndarray: data in the format of np.ndarray.

        Raises:
            ValueError: If the primary HDU contains no data.
        """
        if getattr(self, 'data', None) is None:
            self.gen_data(**kwargs)
        return self.data

    def _read_cd(self) -> None:
        h = self.header
        cdij = ['CD1_1', 'CD1_2', 'CD2_1', 'CD2_2']
        if not np.all([k in list(h.keys()) for k in cdij]):
            self.wcsrot = False
            self.Mcd = None
            return

        self.wcsrot = True
        cd11, cd12, cd21, cd22 = [h[k] for k in cdij]
        self.Mcd = [[cd11, cd12], [cd21, cd22]]
        if cd21 == 0:
            rho_a = 0
        else:
            rho_a = np.arctan2(np.abs(cd21), np.sign(cd21) * cd11)
        if cd12 == 0:
            rho_b = 0
        else:
            rho_b = np.arctan2(np.abs(cd12), -np.sign(cd12) * cd22)
        if (drho := np.abs(np.degrees(rho_a - rho_b))) > 1.0:
            print('Angles from (CD21, CD11) and (CD12, CD22)'
                  f' are different by {drho:.2} degrees.')
        crota2 = (rho_a + rho_b) / 2.
        sin_rho = np.sin(crota2)
        cos_rho = np.cos(crota2)
        cdelt1 = cd11 * cos_rho + cd21 * sin_rho
        cdelt2 = -cd12 * sin_rho + cd22 * cos_rho
        crota2 = np.degrees(crota2)
        h['CDELT1'] = cdelt1
        h['CDELT2'] = cdelt2
        for k in cdij:
            del h[k]
        print(f'WCS rotation was found (CROTA2 = {crota2:f} deg).')

    def _recenter_cd(self) -> None:
        """Move the reference pixel and coordinate origin to the image center."""
        h = self.header
        ic = len(self.x) // 2
        jc = len(self.y) // 2
        h['CRPIX1'] = ic + 1
        h['CRPIX2'] = jc + 1
        xc = self.x[ic] / self.dx
        yc = self.y[jc] / self.dy
        xc, yc = dot2d(self.Mcd, [xc, yc])
        newcenter = xy2coord([xc, yc], coordorg=self.get_center())
        xc, yc = coord2xy(coords=newcenter)
        h['CRVAL1'] = xc
        h['CRVAL2'] = yc
        self.x = self.x - self.x[ic]
        self.y = self.y - self.y[jc]

    def _rotate_cd(self) -> None:
        """Resample the image on the recentered grid for a full read."""
        h = self.header
        data = self.get_data()
        x = self.x / (3600 if isdeg(h['CUNIT1']) else 1)
        y = self.y / (3600 if isdeg(h['CUNIT2']) else 1)
        X, Y = np.meshgrid(x, y)
        Mcdinv = np.linalg.inv(self.Mcd)
        xnew, ynew = dot2d(Mcdinv, [X, Y])
        datanew = RGIxy(self.y / self.dy, self.x / self.dx,
                        data, (ynew, xnew))
        self.data = datanew
        print('Data values were interpolated for WCS rotation.')

    def _get_genx_geny(self, center: str | None,
                       dist: float
                       ) -> tuple[Callable[[np.ndarray | None], None],
                                  Callable[[np.ndarray | None], None]]:
        h = self.header
        cxy = (0, 0)
        if center is not None and not self.wcsrot:
            coordorg = self.get_center()
            if coordorg is not None:
                cxy = coord2xy(center, coordorg)
        slabel = ['x', 'y']

        def wrapper(i: int) -> Callable[[np.ndarray | None], None]:
            def gen_s(s_in: np.ndarray | None) -> None:
                if h.get(f'NAXIS{i+1}') is None or s_in is None:
                    s, ds = None, None
                else:
                    if str(h.get(f'CTYPE{i+1}', '')).strip().upper() == 'LINEAR':
                        # Linear CRVAL is an offset, not an absolute sky center.
                        s_in = s_in + h[f'CRVAL{i+1}']
                    s = (s_in - cxy[i]) * dist
                    if isdeg(h[f'CUNIT{i+1}']):
                        s *= 3600.
                    ds = None if len(s) <= 1 else _normalize_float(s[1] - s[0])
                setattr(self, f'{slabel[i]}', s)
                setattr(self, f'd{slabel[i]}', ds)
            return gen_s

        return wrapper(0), wrapper(1)

    def _get_genv(self, restfreq: FloatInput | None, vsys: float,
                  pv: bool) -> Callable[[np.ndarray | None], None]:
        h = self.header

        def gen_v(v_in: np.ndarray | None) -> None:
            vaxis = '2' if pv else '3'
            if h.get(f'NAXIS{vaxis}') is None or v_in is None:
                self.v, self.dv = None, None
                return

            v = v_in + h[f'CRVAL{vaxis}']
            key = f'CUNIT{vaxis}'
            cunitv = h[key].strip()
            match cunitv:
                case 'Hz' | 'HZ':
                    if restfreq is None:
                        freq = np.mean(v)
                        print('restfreq is assumed to be'
                              ' the mean channel frequency.')
                    else:
                        freq = restfreq
                    if freq == 0:
                        print('v is read as is, because restfreq=0.')
                    else:
                        v = (1 - v / freq) * cu.c_kms - vsys
                case 'm/s' | 'M/S':
                    print(f'{key}={cunitv} found.')
                    v = v * 1e-3 - vsys
                case 'km/s' | 'KM/S':
                    print(f'{key}={cunitv} found.')
                    v = v - vsys
                case _:
                    print(f'Unknown CUNIT3 {cunitv} found.'
                          ' v is read as is.')
            dv = None if len(v) <= 1 else _normalize_float(v[1] - v[0])
            self.v, self.dv = v, dv

        return gen_v

    def _get_array(self, i: int) -> np.ndarray | None:
        h = self.header
        n = h.get(f'NAXIS{i:d}')
        if n is None:
            return None

        s = (np.arange(n) - h[f'CRPIX{i:d}'] + 1) * h[f'CDELT{i:d}']
        return s

    def gen_grid(self, center: str | None = None, dist: float = 1.,
                 restfreq: FloatInput | None = None, vsys: float = 0.,
                 pv: bool = False) -> None:
        """Generate grids relative to the center and vsys.

        LINEAR spatial axes retain their CRVAL offsets and are not recentered
        using sky coordinates. Degree-valued spatial grids are converted to
        arcseconds before distance scaling.

        With a full spatial CD matrix, this method recenters the sky grid
        and replaces the cached image with interpolated pixels. Call
        get_grid() before get_data() to retrieve the corrected image.

        Args:
            center (str, optional): Center for the spatial grids.
                Defaults to None.
            dist (float, optional): The spatial grids are multiplied by
                dist. Defaults to 1..
            restfreq (float, optional): Rest frequency for converting
                frequencies to velocities. None uses RESTFRQ, then RESTFREQ,
                then the mean channel frequency including CRVAL. An explicit
                zero leaves frequency coordinates in Hz and does not apply
                vsys. Defaults to None.
            vsys (float, optional): The velocity is relative to vsys.
                Defaults to 0..
            pv (bool, optional): Mode for position-velocity diagram.
                Defaults to False.
        """
        self._grid_coordinates(center, dist, restfreq, vsys, pv)
        if self.wcsrot:
            self._rotate_cd()

    def _grid_coordinates(self, center: str | None, dist: float,
                          restfreq: FloatInput | None, vsys: float, pv: bool
                          ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Generate coordinate vectors without loading or resampling pixels."""
        h = self.get_header()
        # WCS rotation (Calabretta & Greisen 2002, Astronomy & Astrophysics, 395, 1077)
        self._read_cd()
        # PV offsets do not require a sky reference, even with an explicit center.
        gen_x, gen_y = self._get_genx_geny(None if pv else center, dist)
        if restfreq is None:
            restfreq = h.get('RESTFRQ')
            if restfreq is None:
                restfreq = h.get('RESTFREQ')
        gen_v = self._get_genv(restfreq, vsys, pv)
        if pv:
            gen_x(self._get_array(1))
            gen_v(self._get_array(2))
            self.y, self.dy = None, None
        else:
            gen_x(self._get_array(1))
            gen_y(self._get_array(2))
            gen_v(self._get_array(3))
        if self.wcsrot:
            self._recenter_cd()
        return self.x, self.y, self.v

    def get_grid(self, **kwargs: Any
                 ) -> tuple[np.ndarray | None, np.ndarray | None,
                            np.ndarray | None]:
        """Output the grids, [x, y, v]. This method can take the
        arguments of gen_grid().

        Returns:
            tuple: (x, y, v).
        """
        if not np.all([hasattr(self, s) for s in ['x', 'y', 'v']]):
            self.gen_grid(**kwargs)
        return self.x, self.y, self.v

    def trim(self, rmax: float = 1e10, xoff: float = 0., yoff: float = 0.,
             vmin: float = -1e10, vmax: float = 1e10,
             pv: bool = False) -> None:
        """Trim the data and grids. The data range will be from xoff -
        rmax, yoff - rmax, vmin to xoff + rmax, yoff + rmax, vmax.

        Args:
            rmax (float, optional): Defaults to 1e10.
            xoff (float, optional): Defaults to 0..
            yoff (float, optional): Defaults to 0..
            vmin (float, optional): Defaults to -1e10.
            vmax (float, optional): Defaults to 1e10.
            pv (bool, optional): Mode for position-velocity diagram.
                Defaults to False.
        """
        data = self.data if hasattr(self, 'data') else None
        x = self.x if hasattr(self, 'x') else None
        y = self.y if hasattr(self, 'y') else None
        v = self.v if hasattr(self, 'v') else None
        self.data, grid = trim(data=data, x=x, y=y, v=v,
                               xlim=[xoff - rmax, xoff + rmax],
                               ylim=[yoff - rmax, yoff + rmax],
                               vlim=[vmin, vmax], pv=pv)
        self.x, self.y, self.v = grid


def fits2data(fitsimage: PathInput,
              Tb: bool = False, log: bool = False, dist: float = 1.,
              sigma: float | numbers.Number | str | None = None,
              restfreq: FloatInput | None = None,
              center: str | None = None,
              vsys: float = 0., pv: bool = False, **kwargs: Any
              ) -> tuple[np.ndarray, tuple[np.ndarray | None,
                                           np.ndarray | None,
                                           np.ndarray | None],
                         np.ndarray, str | None,
                         FloatScalar | numbers.Number | None]:
    """Extract data from a fits file. kwargs are arguments of
    FitsData.trim().

    Args:
        fitsimage (str or os.PathLike): Input fits name.
        Tb (bool, optional): True means output data are brightness
            temperature. Defaults to False.
        log (bool, optional): True means output data are logarithmic.
            Defaults to False.
        dist (float, optional): Change x and y in arcsec to au. Defaults
            to 1..
        sigma (float or numbers.Number or str or None, optional):
            Noise level or estimation method. Supplied real scalars become
            Python floats, except that extended precision is preserved.
            Defaults to None.
        restfreq (float, optional): Used for velocity and brightness
            temperature. Defaults to None.
        center (str, optional): Text coordinates. Defaults to None.
        vsys (float, optional): In the unit of km/s. Defaults to 0.
        pv (bool, optional): True means PV fits file. Defaults to False.

    Returns:
        tuple: (data, (x, y, v), (bmaj, bmin, bpa), bunit, rms)
    """
    with FitsData(fitsimage) as fd:
        fd.gen_data(Tb=Tb, log=log, drop=True, restfreq=restfreq)
        rms = None
        if sigma is not None:
            rms = estimate_rms(fd.data, sigma)
        fd.gen_grid(center=center, dist=dist, restfreq=restfreq, vsys=vsys, pv=pv)
        fd.trim(pv=pv, **kwargs)
        beam = fd.get_beam(dist=dist)
        bunit = fd.get_header('BUNIT')
        return fd.data, (fd.x, fd.y, fd.v), beam, bunit, rms


def _prepare_fits_axes(header: dict[str, Any] | fits.Header, naxis: int) -> None:
    """Fill missing axis types and units and normalize known unit spellings."""
    ctypes = ('RA---SIN', 'DEC--SIN', 'FREQ')
    units = ('deg', 'deg', 'Hz')
    aliases = {'DEG': 'deg', 'Deg': 'deg', 'HZ': 'Hz', 'hz': 'Hz'}
    for i in range(naxis):
        header.setdefault(f'CTYPE{i+1}', ctypes[i])
    for i in range(naxis):
        key = f'CUNIT{i+1}'
        old = header.setdefault(key, units[i]).strip()
        if old in aliases:
            standard = aliases[old]
            header[key] = standard
            print(f'{key}={old} has been changed to {key}={standard}.')


def data2fits(d: np.ndarray, h: dict[str, Any] | fits.Header = {},
              templatefits: PathInput | None = None,
              fitsimage: str = 'test') -> None:
    """Make a fits file from a N-D array.

    Args:
        d (np.ndarray): N-D array.
        h (dict or fits.Header, optional): Additional FITS header. Defaults to {}.
        templatefits (str or os.PathLike, optional):
            FITS file whose header is used as a template. Defaults to None.
        fitsimage (str, optional): Output filename, with or without
            '.fits'. Existing files with the same name are overwritten.
            Defaults to 'test'.
    """
    from astropy import wcs

    if templatefits is None:
        _h = {}
    else:
        with FitsData(templatefits) as fd:
            _h = fd.get_header()
    _h.update(h)
    naxis = np.ndim(d)
    w = wcs.WCS(naxis=naxis)
    if _h == {}:
        w.wcs.crpix = [0] * naxis
        w.wcs.crval = [0] * naxis
        w.wcs.cdelt = [1] * naxis
    _prepare_fits_axes(_h, naxis)
    w.wcs.ctype = [_h[f'CTYPE{i+1}'] for i in range(naxis)]
    w.wcs.cunit = [_h[f'CUNIT{i+1}'] for i in range(naxis)]
    _h.setdefault('BUNIT', 'Jy/beam')
    if naxis >= 3:
        _h.setdefault('SPECSYS', 'LSRK')
    header = w.to_header()
    hdu = fits.PrimaryHDU(d, header=header)
    for k, v in _h.items():
        if v is not None and 'COMMENT' not in k and 'HISTORY' not in k:
            hdu.header[k] = v
    hdu = fits.HDUList([hdu])
    hdu.writeto(fitsimage.removesuffix('.fits') + '.fits', overwrite=True)
