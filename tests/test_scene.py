import numpy as np
from src.geometry.scene import rot_x, rot_y, rot_z


def test_rot_z_90_degrees():
    R = rot_z(np.deg2rad(90))
    result = R @ np.array([1.0, 0.0, 0.0])
    assert np.allclose(result, [0.0, 1.0, 0.0])


def test_rotations_are_proper():
    # A proper rotation keeps lengths and doesn't mirror things.
    for R in (rot_x(0.7), rot_y(-1.1), rot_z(2.0)):
        assert np.allclose(R @ R.T, np.eye(3))        # "orthonormal"
        assert np.isclose(np.linalg.det(R), 1.0)      # no mirror flip