import numpy as np
from src.geometry.scene import CArmGeometry, Device, place_device, rot_x, rot_y, rot_z
from src.projection.projection import projection_matrix, project_points
from src.pose_estimation.pnp import estimate_pose_pnp, pose_error

geo, dev = CArmGeometry(), Device.synthetic()
alpha = np.deg2rad(30)
R_true = rot_z(np.deg2rad(25)) @ rot_y(np.deg2rad(-15)) @ rot_x(np.deg2rad(10))
t_true = np.array([5.0, -10.0, -30.0])
P = projection_matrix(geo, alpha)
uv_clean = project_points(P, place_device(dev, R_true, t_true))

subsets = {
    "0-3 (collinear shaft)":          [0, 1, 2, 3],
    "0-3 + 6 (line + 1 point)":       [0, 1, 2, 3, 6],
    "0-3 + 6,7 (non-coplanar)":       [0, 1, 2, 3, 6, 7],
    "all 8":                          list(range(8)),
}


def evaluate(idx, uv_obs):
    """Run PnP on a subset; return (total rot err, shaft err, trans err, reproj err)."""
    R_est, t_est = estimate_pose_pnp(dev.keypoints_D[idx], uv_obs[idx], geo, alpha)
    rot_err, trans_err = pose_error(R_est, t_est, R_true, t_true)
    # shaft axis = device Z axis expressed in the world
    cosang = np.clip(R_est[:, 2] @ R_true[:, 2], -1, 1)
    shaft_err = np.degrees(np.arccos(cosang))
    # does the estimated pose still explain the observed image?
    uv_est = project_points(P, place_device(dev, R_est, t_est))
    reproj = np.linalg.norm(uv_est[idx] - uv_obs[idx], axis=1).mean()
    return rot_err, shaft_err, trans_err, reproj


print("=== Noise-free, one run per subset ===")
print(f"{'keypoints':<28}{'rot [deg]':>10}{'shaft [deg]':>13}{'trans [mm]':>12}{'reproj [px]':>13}")
for name, idx in subsets.items():
    try:
        r, s, t, e = evaluate(idx, uv_clean)
        print(f"{name:<28}{r:>10.3f}{s:>13.3f}{t:>12.3f}{e:>13.5f}")
    except Exception as ex:
        print(f"{name:<28}  FAILED: {type(ex).__name__}")

print("\n=== With 1 px noise, median of 200 trials ===")
rng = np.random.default_rng(42)
print(f"{'keypoints':<28}{'rot [deg]':>10}{'shaft [deg]':>13}{'trans [mm]':>12}{'failed':>8}")
for name, idx in subsets.items():
    res, failed = [], 0
    for _ in range(200):
        uv_noisy = uv_clean + rng.normal(0.0, 1.0, uv_clean.shape)
        try:
            res.append(evaluate(idx, uv_noisy)[:3])
        except Exception:
            failed += 1
    if res:
        m = np.median(np.array(res), axis=0)
        print(f"{name:<28}{m[0]:>10.3f}{m[1]:>13.3f}{m[2]:>12.3f}{failed:>8}")
    else:
        print(f"{name:<28}  all runs failed")