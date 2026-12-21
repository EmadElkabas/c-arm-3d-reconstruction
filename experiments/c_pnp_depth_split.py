import numpy as np
from src.geometry.scene import CArmGeometry, Device, place_device, rot_x, rot_y, rot_z
from src.projection.projection import projection_matrix, project_points
from src.pose_estimation.pnp import estimate_pose_pnp

rng = np.random.default_rng(42)
geo, dev = CArmGeometry(), Device.synthetic()
alpha = np.deg2rad(30)
R_true = rot_z(np.deg2rad(25)) @ rot_y(np.deg2rad(-15)) @ rot_x(np.deg2rad(10))
t_true = np.array([5.0, -10.0, -30.0])
uv_clean = project_points(projection_matrix(geo, alpha),
                          place_device(dev, R_true, t_true))

beam = t_true - geo.source_position(alpha)       # source -> device origin
beam /= np.linalg.norm(beam)

along, lateral = [], []
for _ in range(200):
    uv = uv_clean + rng.normal(0.0, 1.0, uv_clean.shape)
    _, t_est = estimate_pose_pnp(dev.keypoints_D, uv, geo, alpha)
    d = t_est - t_true
    a = d @ beam
    along.append(abs(a))
    lateral.append(np.linalg.norm(d - a * beam))

print(f"median error ALONG the beam : {np.median(along):.3f} mm")
print(f"median error SIDEWAYS       : {np.median(lateral):.3f} mm")