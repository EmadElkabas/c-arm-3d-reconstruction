import numpy as np
from src.geometry.scene import rot_x, rot_y, rot_z, CArmGeometry, Device, place_device


def test_rot_z_90_degrees():
    R = rot_z(np.deg2rad(90))
    result = R @ np.array([1.0, 0.0, 0.0])
    assert np.allclose(result, [0.0, 1.0, 0.0])


def test_rotations_are_proper():
    # A proper rotation keeps lengths and doesn't mirror things.
    for R in (rot_x(0.7), rot_y(-1.1), rot_z(2.0)):
        assert np.allclose(R @ R.T, np.eye(3))        # "orthonormal"
        assert np.isclose(np.linalg.det(R), 1.0)      # no mirror flip

def test_source_stays_on_sphere():
    geo = CArmGeometry()
    for a in np.linspace(-1.2, 1.2, 7):
        assert np.isclose(np.linalg.norm(geo.source_position(a)), geo.sod)


def test_source_detector_distance_is_sid():
    geo = CArmGeometry()
    for a, b in [(0.3, 0.1), (-0.8, 0.4)]:
        d = np.linalg.norm(geo.detector_center(a, b) - geo.source_position(a, b))
        assert np.isclose(d, geo.sid)


def test_place_device_is_rigid():
    # Moving the toy must not change distances between its points.
    dev = Device.synthetic()
    R = rot_z(0.5) @ rot_x(-0.3)
    X_W = place_device(dev, R, np.array([1.0, 2.0, 3.0]))
    d_before = np.linalg.norm(dev.keypoints_D[0] - dev.keypoints_D[3])
    d_after = np.linalg.norm(X_W[0] - X_W[3])
    assert np.isclose(d_before, d_after)


def test_place_device_identity_pose_is_pure_shift():
    dev = Device.synthetic()
    t = np.array([5.0, -2.0, 7.0])
    X_W = place_device(dev, np.eye(3), t)
    assert np.allclose(X_W, dev.keypoints_D + t)       