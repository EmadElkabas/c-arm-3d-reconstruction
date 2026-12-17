import numpy as np
import matplotlib.pyplot as plt
from src.geometry.scene import Device, CArmGeometry, place_device, rot_x, rot_y, rot_z

device = Device.synthetic()
geo = CArmGeometry()

# Where the toy sits in the room (a made-up "true" pose)
R_WD = rot_z(np.deg2rad(25)) @ rot_y(np.deg2rad(-15)) @ rot_x(np.deg2rad(10))
t_WD = np.array([5.0, -10.0, -30.0])
X_W = place_device(device, R_WD, t_WD)

alpha = np.deg2rad(30)
S = geo.source_position(alpha)
Dc = geo.detector_center(alpha)

print("source position:", np.round(S, 1), " distance to isocenter:", np.linalg.norm(S))
print("detector center:", np.round(Dc, 1), " distance to source:", np.linalg.norm(Dc - S))

fig = plt.figure(figsize=(7, 7))
ax = fig.add_subplot(projection="3d")
ax.scatter(*X_W.T, c="C0", label="device keypoints")
ax.scatter(*S, c="r", marker="^", s=80, label="X-ray source")
ax.scatter(*Dc, c="g", marker="s", s=80, label="detector center")
ax.scatter(0, 0, 0, c="k", marker="x", label="isocenter")
ax.plot(*np.stack([S, Dc]).T, "k--", lw=0.8)
ax.set_xlabel("X [mm]"); ax.set_ylabel("Y [mm]"); ax.set_zlabel("Z [mm]")
ax.legend()
plt.tight_layout()
plt.savefig("results/a_scene.png", dpi=150)
plt.show()