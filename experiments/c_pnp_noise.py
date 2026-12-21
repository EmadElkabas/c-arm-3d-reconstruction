import numpy as np
from src.geometry.scene import CArmGeometry, Device, place_device, rot_x, rot_y, rot_z
from src.projection.projection import projection_matrix, project_points
from src.pose_estimation.pnp import estimate_pose_pnp, pose_error

rng = np.random.default_rng(42)          # fixed seed = reproducible numbers
geo, dev = CArmGeometry(), Device.synthetic()
alpha = np.deg2rad(30)

R_true = rot_z(np.deg2rad(25)) @ rot_y(np.deg2rad(-15)) @ rot_x(np.deg2rad(10))
t_true = np.array([5.0, -10.0, -30.0])
uv_clean = project_points(projection_matrix(geo, alpha),
                          place_device(dev, R_true, t_true))

print(f"{'noise [px]':>10} | {'rot err median [deg]':>20} | {'trans err median [mm]':>21}")
for sigma in [0.0, 0.1, 0.5, 1.0, 2.0, 5.0]:
    rot_errs, trans_errs = [], []
    for _ in range(200):
        uv_noisy = uv_clean + rng.normal(0.0, sigma, uv_clean.shape)
        R_est, t_est = estimate_pose_pnp(dev.keypoints_D, uv_noisy, geo, alpha)
        r, t = pose_error(R_est, t_est, R_true, t_true)
        rot_errs.append(r); trans_errs.append(t)
    print(f"{sigma:>10.1f} | {np.median(rot_errs):>20.3f} | {np.median(trans_errs):>21.3f}")