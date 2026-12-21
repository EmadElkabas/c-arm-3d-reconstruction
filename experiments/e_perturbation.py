import numpy as np
from src.geometry.scene import CArmGeometry, Device, place_device, rot_x, rot_y, rot_z
from src.projection.projection import (projection_matrix, perturbed_projection_matrix,
                                       project_points)
from src.triangulation.triangulate import triangulate_points
from src.pose_estimation.pnp import estimate_pose_pnp, pose_error

geo, dev = CArmGeometry(), Device.synthetic()
R_true = rot_z(np.deg2rad(25)) @ rot_y(np.deg2rad(-15)) @ rot_x(np.deg2rad(10))
t_true = np.array([5.0, -10.0, -30.0])
X_W = place_device(dev, R_true, t_true)


def triangulation_effect(angles_deg, **perturb):
    """Images from the TRUE geometry, reconstruction with the NOMINAL one."""
    P_nom = [projection_matrix(geo, np.deg2rad(a)) for a in angles_deg]
    P_true = [perturbed_projection_matrix(geo, np.deg2rad(a), **perturb) for a in angles_deg]
    uv = [project_points(P, X_W) for P in P_true]          # no noise
    X_est = triangulate_points(P_nom, uv)
    err3d = np.linalg.norm(X_est - X_W, axis=1).mean()
    reproj = np.mean([np.linalg.norm(project_points(P, X_est) - u, axis=1).mean()
                      for P, u in zip(P_nom, uv)])
    return err3d, reproj


def pnp_effect(alpha_deg, **perturb):
    a = np.deg2rad(alpha_deg)
    uv = project_points(perturbed_projection_matrix(geo, a, **perturb), X_W)
    R_est, t_est = estimate_pose_pnp(dev.keypoints_D, uv, geo, a)   # nominal geometry
    return pose_error(R_est, t_est, R_true, t_true)


cases = [
    ("detector shift du [px]",  "du",      [1.0, 3.0, 10.0]),
    ("gantry angle error [deg]", "d_alpha", [0.1, 0.25, 0.5]),
    ("SID error [mm]",          "d_sid",   [2.0, 5.0, 10.0]),
    ("SOD error [mm]",          "d_sod",   [2.0, 5.0, 10.0]),
]

two_views = [0, 60]
ten_views = list(np.linspace(0, 90, 10))

print("No image noise: all errors come from the wrong geometry.\n")
print(f"{'perturbation':<26}{'value':>7} | {'2 views':^21} | {'10 views':^21} | {'PnP, 1 view @30deg':^22}")
print(f"{'':<26}{'':>7} | {'3D [mm]':>10}{'reproj [px]':>11} | {'3D [mm]':>10}{'reproj [px]':>11} | {'rot [deg]':>10}{'trans [mm]':>12}")
for name, key, values in cases:
    for v in values:
        kw = {key: np.deg2rad(v) if key == "d_alpha" else v}
        e2, r2 = triangulation_effect(two_views, **kw)
        e10, r10 = triangulation_effect(ten_views, **kw)
        rot, trans = pnp_effect(30, **kw)
        print(f"{name:<26}{v:>7.2f} | {e2:>10.3f}{r2:>11.3f} | {e10:>10.3f}{r10:>11.3f} | {rot:>10.3f}{trans:>12.3f}")