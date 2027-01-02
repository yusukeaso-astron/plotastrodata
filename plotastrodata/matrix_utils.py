import numpy as np


def Mfac(f0: float = 1, f1: float = 1) -> np.ndarray:
    """2 x 2 matrix for (x,y) --> (f0 * x, f1 * y).

    Args:
        f0 (float, optional): Defaults to 1.
        f1 (float, optional): Defaults to 1.

    Returns:
        np.ndarray: Matrix for the multiplication.
    """
    return np.array([[f0, 0], [0, f1]])


def Mrot(pa: float = 0) -> np.ndarray:
    """2 x 2 matrix for rotation.

    Args:
        pa (float, optional): How many degrees are the image rotated by.
            Defaults to 0.

    Returns:
        np.ndarray: Matrix for the rotation.
    """
    p = np.radians(pa)
    return np.array([[np.cos(p), -np.sin(p)], [np.sin(p), np.cos(p)]])


def dot2d(M: np.ndarray | list[list[float]] = [[1, 0], [0, 1]],
          a: np.ndarray | list[float | np.ndarray] = [0, 0]) -> np.ndarray:
    """Multiply a 2 x 2 matrix by (x,y) with arrays of x and y.

    Args:
        M (np.ndarray, optional): 2 x 2 matrix. Defaults to [[1, 0], [0,
            1]].
        a (np.ndarray or list, optional): Pair of scalars or arrays.
            Defaults to [0, 0].

    Returns:
        np.ndarray: The 2D vector after the matrix multiplied.
    """
    if (type(M) is np.ndarray and M.shape == (2, 2)
            and M.dtype == np.float64 and M.flags.c_contiguous
            and ((type(a) in (list, tuple) and len(a) == 2)
                 or (type(a) is np.ndarray and a.ndim >= 2
                     and a.shape[0] == 2))):
        ax, ay = a
        if (type(ax) is np.ndarray and type(ay) is np.ndarray
                and ax.shape == ay.shape and ax.size >= 65_536
                and ax.dtype == ay.dtype == np.float64
                and ax.flags.c_contiguous and ay.flags.c_contiguous):
            result = np.empty((2, *ax.shape), dtype=np.float64)
            scratch = np.empty_like(ax)
            for i in range(2):
                np.multiply(M[i, 0], ax, out=result[i])
                np.multiply(M[i, 1], ay, out=scratch)
                np.add(result[i], scratch, out=result[i])
            return result

    x = M[0][0] * np.asarray(a[0]) + M[0][1] * np.asarray(a[1])
    y = M[1][0] * np.asarray(a[0]) + M[1][1] * np.asarray(a[1])
    return np.array([x, y])


def Mrot3d(t: float, axis: int = 3) -> np.ndarray:
    """3D rotation matrix around a specified axis.

    This function creates a 3x3 rotation matrix for rotating coordinates
    around
    the x-axis (axis=1), y-axis (axis=2), or z-axis (axis=3) by t
    degrees.

    Args:
        t (float): Rotation angle in degrees.
        axis (int, optional): Axis to rotate around - 1 for x-axis, 2
            for y-axis, 3 for z-axis. Defaults to 3.

    Returns:
        np.ndarray: 3x3 rotation matrix that rotates coordinates around
        the specified axis by t degrees.
    """
    if axis not in [1, 2, 3]:
        raise ValueError('axis must be 1, 2, or 3.')
    cos_t = np.cos(np.radians(t))
    sin_t = np.sin(np.radians(t))
    match axis:
        case  1:
            m = [[1, 0, 0],
                 [0, cos_t, -sin_t],
                 [0, sin_t, cos_t]]
        case 2:
            m = [[cos_t, 0, sin_t],
                 [0, 1, 0],
                 [-sin_t, 0, cos_t]]
        case 3:
            m = [[cos_t, -sin_t, 0],
                 [sin_t, cos_t, 0],
                 [0, 0, 1]]
    return np.array(m)
