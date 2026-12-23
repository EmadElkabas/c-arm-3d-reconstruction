import numpy as np
import matplotlib.pyplot as plt
from src.geometry.scene import CArmGeometry, Device, place_device, rot_x, rot_y, rot_z
from src.simulation.scan import breathing_motion, simulate_scan, static_pins

geo = CArmGeometry()
R = rot_z(np.deg2rad(25)) @ rot_y(np.deg2rad(-15)) @ rot_x(np.deg2rad(10))
device = place_device(Device.synthetic(), R, np.array([5.0, -10.0, -30.0]))
pins = static_pins()

V = 40
deg = np.linspace(-100, 100, V)
alphas = np.deg2rad(deg)
breathing = breathing_motion(V, amplitude_mm=1.0, n_cycles=4)
px_per_mm = geo.sid / geo.pixel_spacing / geo.sod
no_shift = np.zeros((V, 2))
wobble = np.column_stack([np.zeros(V), px_per_mm * breathing])   # same size in pixels


def mean_dv(X, shifts, motion=None):
    """Average vertical keypoint movement per view, compared to the ideal scan."""
    moved = simulate_scan(X, geo, alphas, shifts, motion)
    return (moved - simulate_scan(X, geo, alphas, no_shift))[..., 1].mean(axis=1)


dev_wobble, dev_breath = mean_dv(device, wobble), mean_dv(device, no_shift, breathing)
pin_wobble, pin_breath = mean_dv(pins, wobble), mean_dv(pins, no_shift)   # pins don't breathe

print(f"device: largest movement, wobble    = {np.abs(dev_wobble).max():.3f} px")
print(f"device: largest movement, breathing = {np.abs(dev_breath).max():.3f} px")
print(f"device: largest difference          = {np.abs(dev_wobble - dev_breath).max():.3f} px")
print(f"pins:   largest movement, wobble    = {np.abs(pin_wobble).max():.3f} px")
print(f"pins:   largest movement, breathing = {np.abs(pin_breath).max():.3f} px")

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, w, b, title in [(axes[0], dev_wobble, dev_breath, "Moving device"),
                        (axes[1], pin_wobble, pin_breath, "Static pins")]:
    ax.plot(deg, w, label="gantry wobble")
    ax.plot(deg, b, "--", label="breathing")
    ax.set_title(title)
    ax.set_xlabel("gantry angle [deg]")
axes[0].set_ylabel("vertical movement [px]")
axes[0].legend()
plt.tight_layout()
plt.savefig("results/g_wobble_vs_breathing.png", dpi=150)
plt.show()