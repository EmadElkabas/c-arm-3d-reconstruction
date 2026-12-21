import numpy as np
from src.geometry.scene import CArmGeometry, Device, place_device, rot_x, rot_y, rot_z
from src.projection.projection import projection_matrix, project_points
from src.pose_estimation.pnp import estimate_pose_pnp, pose_error


def _setup(alpha):
    geo = CArmGeometry()
    dev = Device.synthetic()
    R_true = rot_z(0.4) @ rot_y(-0.3) @ rot_x(0.2)
    t_true = np.array([5.0, -10.0, -30.0])
    uv = project_points(projection_matrix(geo, alpha), place_device(dev, R_true, t_true))
    return geo, dev, R_true, t_true, uv


def test_noise_free_pose_is_recovered_exactly():
    for alpha in (0.0, 0.5, -0.9):
        geo, dev, R_true, t_true, uv = _setup(alpha)
        R_est, t_est = estimate_pose_pnp(dev.keypoints_D, uv, geo, alpha)
        rot_err, trans_err = pose_error(R_est, t_est, R_true, t_true)
        assert rot_err < 1e-4
        assert trans_err < 1e-4


def test_pose_error_is_zero_for_identical_poses():
    R = rot_z(0.3)
    t = np.array([1.0, 2.0, 3.0])
    assert pose_error(R, t, R, t) == (0.0, 0.0)