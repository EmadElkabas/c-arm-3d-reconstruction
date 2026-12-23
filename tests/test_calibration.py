import numpy as np
from src.geometry.scene import CArmGeometry, Device, place_device, rot_x, rot_y, rot_z
from src.projection.projection import intrinsic_matrix
from src.calibration.wobble import smooth_wobble
from src.calibration.calibrate import (calibrate, rigid_fit, project_all,
                                       _nominal_cameras)
from src.pose_estimation.pnp import pose_error


def test_rigid_fit_recovers_known_transform():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(10, 3)) * 30
    R = rot_z(0.4) @ rot_y(-0.2) @ rot_x(0.1)
    t = np.array([3.0, -2.0, 8.0])
    R_est, t_est = rigid_fit(A, A @ R.T + t)
    assert np.allclose(R_est, R, atol=1e-9) and np.allclose(t_est, t, atol=1e-9)


def test_wobble_is_bounded_and_smooth():
    w = smooth_wobble(200, 5.0, np.random.default_rng(0))
    assert np.isclose(np.abs(w).max(), 5.0)
    assert np.abs(np.diff(w, axis=0)).max() < 0.5      # neighbouring views are similar


def test_wobble_has_zero_mean():
    w = smooth_wobble(37, 5.0, np.random.default_rng(5))
    assert np.allclose(w.mean(axis=0), 0.0, atol=1e-12)


def test_noise_free_calibration_recovers_pose_and_shifts():
    geo, dev = CArmGeometry(), Device.synthetic()
    R_true = rot_z(0.4) @ rot_y(-0.3) @ rot_x(0.2)
    t_true = np.array([5.0, -10.0, -30.0])
    V = 30
    alphas = np.deg2rad(np.linspace(-100, 100, V))
    shifts = smooth_wobble(V, 5.0, np.random.default_rng(3))
    Rs, ts = _nominal_cameras(geo, alphas)
    uv = project_all(place_device(dev, R_true, t_true), Rs, ts,
                     intrinsic_matrix(geo), shifts)
    R, t, est, _ = calibrate(dev.keypoints_D, uv, geo, alphas)
    rot_err, trans_err = pose_error(R, t, R_true, t_true)
    assert rot_err < 0.05 and trans_err < 0.1
    assert np.abs(est - shifts).max() < 0.1