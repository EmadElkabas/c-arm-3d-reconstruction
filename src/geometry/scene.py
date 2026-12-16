import numpy as np


def rot_x(a: float) -> np.ndarray:
    """Rotation by angle a (radians) around the X axis."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0,  0],
                     [0, c, -s],
                     [0, s,  c]])


def rot_y(a: float) -> np.ndarray:
    """Rotation by angle a (radians) around the Y axis."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[ c, 0, s],
                     [ 0, 1, 0],
                     [-s, 0, c]])


def rot_z(a: float) -> np.ndarray:
    """Rotation by angle a (radians) around the Z axis."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]])