import numpy as np
import matplotlib.pyplot as plt
from src.geometry.scene import Device, CArmGeometry, place_device, rot_x, rot_y, rot_z
from src.projection.projection import projection_matrix, project_points

device = Device.synthetic()
geo = CArmGeometry()

R_WD = rot_z(np.deg2rad(25)) @ rot_y(np.deg2rad(-15)) @ rot_x(np.deg2rad(10))
t_WD = np.array([5.0, -10.0, -30.0])
X_W = place_device(device, R_WD, t_WD)

w, h = geo.det_size_px
fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
for ax, deg in zip(axes, [0, 30]):
    P = projection_matrix(geo, np.deg2rad(deg))
    uv = project_points(P, X_W)
    print(f"alpha = {deg} deg, pixel coordinates:\n{np.round(uv, 1)}\n")
    ax.scatter(uv[:, 0], uv[:, 1], c="C0")
    ax.plot(uv[:4, 0], uv[:4, 1], "C0-", lw=0.8)    # draw the shaft
    for i, (u, v) in enumerate(uv):
        ax.annotate(str(i), (u, v), textcoords="offset points", xytext=(4, 4))
    ax.set_xlim(0, w); ax.set_ylim(h, 0)            # v grows downward like an image
    ax.set_aspect("equal"); ax.set_title(f"Detector image, alpha = {deg} deg")
    ax.set_xlabel("u [px]"); ax.set_ylabel("v [px]")
plt.tight_layout()
plt.savefig("results/b_projection.png", dpi=150)
plt.show()