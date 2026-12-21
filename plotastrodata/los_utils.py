import numpy as np

from plotastrodata._type_utils import FloatInput, FloatScalar, _normalize_float
from plotastrodata.matrix_utils import Mrot3d


def obs2sys(xobs: FloatInput | list[float] | np.ndarray,
            yobs: FloatInput | list[float] | np.ndarray,
            zobs: FloatInput | list[float] | np.ndarray,
            pa: float = 0, incl: float = 0, phi0: float = 0, theta0: float = 90,
            polar: bool = False) -> np.ndarray:
    """Convert observed coordinates to system coordinates. In the system
    coordinates, the observer is at the direction of (0, -sin i, cos i).
    The observer's +z (i.e., line-of-sight) is from the observer to the
    system center. The system's x coordinate and the observer's x
    coordinate have opposite signs.

    Args:
        xobs (float or np.floating or list or np.ndarray): Observed
            x-coordinates. The distance to the east.
        yobs (float or np.floating or list or np.ndarray): Observed
            y-coordinates. The distance to the north.
        zobs (float or np.floating or list or np.ndarray): Observed
            z-coordinates. The line-of-sight distance.
        pa (float, optional): Position angle of the "blueshifted
            outflow" (not the disk major axis) in degrees from yobs
            (north) to xobs (east). Defaults to 0.
        incl (float, optional): Inclination of the system in degrees.
            i=0 means face-on. Defaults to 0.
        phi0 (float, optional): Azimuthal angle of the system in
            degrees, relative to the system that is observed. Defaults
            to 0.
        theta0 (float, optional): Polar angle of the x-axis of the
            system in degrees, relative to the x-axis of the system that
            is observed. Defaults to 90.
        polar (bool, optional): If True, the coordinates are in polar
            coordinates, where theta and phi are in radian. Defaults to
            False.

    Returns:
        np.ndarray: System x, y, z coordinates ([xsys, ysys, zsys]) or
        r, theta, phi coordinates ([r, theta, phi]). The polar
        coordinates are in radian.
    """
    x = np.array([xobs, yobs, zobs])
    x = np.tensordot(Mrot3d(pa, axis=3), x, axes=([1], [0]))
    x = np.tensordot(Mrot3d(-incl, axis=1), x, axes=([1], [0]))
    x = np.tensordot(np.diag([-1, 1, -1]), x, axes=([1], [0]))
    x = np.tensordot(Mrot3d(-phi0, axis=3), x, axes=([1], [0]))
    x = np.tensordot(Mrot3d(90 - theta0, axis=2), x, axes=([1], [0]))

    if polar:
        xsys, ysys, zsys = x
        r = np.sqrt(xsys**2 + ysys**2 + zsys**2)
        theta = np.arccos(zsys / r)
        phi = np.arctan2(ysys, xsys)
        return np.array([r, theta, phi])
    else:
        return x


def sys2obs(xsys: FloatInput | list[float] | np.ndarray,
            ysys: FloatInput | list[float] | np.ndarray,
            zsys: FloatInput | list[float] | np.ndarray,
            pa: float = 0, incl: float = 0, phi0: float = 0, theta0: float = 90,
            polar: bool = False) -> np.ndarray:
    """Convert system coordinates to observed coordinates. In the system
    coordinates, the observer is at the direction of (0, -sin i, cos i).
    The observer's +z (i.e., line-of-sight) is from the observer to the
    system center. The system's x coordinate and the observer's x
    coordinate have opposite signs.

    Args:
        xsys (float or np.floating or list or np.ndarray): System x-coordinates
            (or r).
        ysys (float or np.floating or list or np.ndarray): System y-coordinates
            (or theta).
        zsys (float or np.floating or list or np.ndarray): System z-coordinates
            (or phi).
        pa (float, optional): Position angle of the "blueshifted
            outflow" (not the disk major axis) in degrees from yobs
            (north) to xobs (east). Defaults to 0.
        incl (float, optional): Inclination of the system in degrees.
            i=0 means face-on. Defaults to 0.
        phi0 (float, optional): Azimuthal angle of the system in
            degrees, relative to the system that is observed. Defaults
            to 0.
        theta0 (float, optional): Polar angle of the x-axis of the
            system in degrees, relative to the x-axis of the system that
            is observed. Defaults to 90.
        polar (bool, optional): If True, the coordinates are in polar
            coordinates, where theta and phi are in radian. Defaults to
            False.

    Returns:
        np.ndarray: Observed x, y, z coordinates ([xobs, yobs, zobs]).
    """
    if polar:
        r, theta, phi = xsys, ysys, zsys
        x = np.array([r * np.sin(theta) * np.cos(phi),
                      r * np.sin(theta) * np.sin(phi),
                      r * np.cos(theta)])
    else:
        x = np.array([xsys, ysys, zsys])

    x = np.tensordot(Mrot3d(theta0 - 90, axis=2), x, axes=([1], [0]))
    x = np.tensordot(Mrot3d(phi0, axis=3), x, axes=([1], [0]))
    x = np.tensordot(np.diag([-1, 1, -1]), x, axes=([1], [0]))
    x = np.tensordot(Mrot3d(incl, axis=1), x, axes=([1], [0]))
    x = np.tensordot(Mrot3d(-pa, axis=3), x, axes=([1], [0]))
    return x


def polarvel2losvel(v_r: FloatInput | np.ndarray,
                    v_theta: FloatInput | np.ndarray,
                    v_phi: FloatInput | np.ndarray,
                    theta: FloatInput | np.ndarray,
                    phi: FloatInput | np.ndarray,
                    incl: float = 0, phi0: float = 0, theta0: float = 90
                    ) -> FloatScalar | np.ndarray:
    """Convert the polar velocities in the system's coordinates to the
    line-of-sight velocity in the observer's coordinates. In the system
    coordinates, the observer is at the direction of (0, -sin i, cos i).
    The observer's +z (i.e., line-of-sight) is from the observer to the
    system. The system's x coordinate and the observer's x coordinate
    have opposite signs.

    Args:
        v_r (float or np.floating or np.ndarray): The velocity component in the
            radial direction.
        v_theta (float or np.floating or np.ndarray): The velocity component in
            the polar angle direction.
        v_phi (float or np.floating or np.ndarray): The velocity component in
            the azimuthal angle direction.
        theta (float or np.floating or np.ndarray): The polar angle in radian
            from the z-axis.
        phi (float or np.floating or np.ndarray): The azimuthal angle in radian
            from the x-axis.
        incl (float, optional): Inclination of the system in degrees.
            i=0 means face-on. Defaults to 0.
        phi0 (float, optional): Azimuthal angle of the system in
            degrees, relative to the system that is observed. Defaults
            to 0.
        theta0 (float, optional): Polar angle of the x-axis of the
            system in degrees, relative to the x-axis of the system that
            is observed. Defaults to 90.

    Returns:
        float or np.longdouble or np.ndarray: The line-of-sight velocity.
        Ordinary scalar results are Python floats; extended-precision
        scalars and computed array dtypes are preserved. Scalar np.longdouble
        inputs retain that result type even on platforms where longdouble has
        the same precision as float64. Array inputs, including
        zero-dimensional arrays, produce arrays.
    """
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    cos_p = np.cos(phi)
    sin_p = np.sin(phi)

    A = np.array([[sin_t * cos_p, cos_t * cos_p, -sin_p],
                 [sin_t * sin_p, cos_t * sin_p, cos_p],
                 [cos_t, -sin_t, np.zeros_like(theta)]])
    A = np.tensordot(Mrot3d(theta0 - 90, axis=2), A, axes=([1], [0]))
    A = np.tensordot(Mrot3d(phi0, axis=3), A, axes=([1], [0]))
    A = np.tensordot(np.diag([-1, 1, -1]), A, axes=([1], [0]))
    A = np.tensordot(Mrot3d(incl, axis=1), A, axes=([1], [0]))
    v_los = A[2, 0] * v_r + A[2, 1] * v_theta + A[2, 2] * v_phi
    array_output = any(isinstance(a, np.ndarray)
                       for a in (v_r, v_theta, v_phi, theta, phi))
    # Some platforms give longdouble the same precision as float64, and
    # NumPy mixed-scalar arithmetic can then discard its scalar type. Restore
    # that type at the public boundary without changing array promotion.
    if not array_output and np.ndim(v_los) == 0 and any(
            isinstance(a, np.longdouble)
            for a in (v_r, v_theta, v_phi, theta, phi, incl, phi0, theta0)):
        v_los = np.longdouble(v_los)
    return _normalize_float(v_los, force_float=True, array_output=array_output)
