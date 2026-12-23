import csv
import numpy as np
import matplotlib.pyplot as plt
from src.calibration.separate import separate
from src.calibration.wobble import smooth_wobble
from src.geometry.scene import CArmGeometry, Device, place_device, rot_x, rot_y, rot_z
from src.simulation.scan import breathing_motion, random_pins, simulate_scan

geo, dev = CArmGeometry(), Device.synthetic()
R = rot_z(np.deg2rad(25)) @ rot_y(np.deg2rad(-15)) @ rot_x(np.deg2rad(10))
X = place_device(dev, R, np.array([5.0, -10.0, -30.0]))
V, SEEDS = 40, 20
alphas = np.deg2rad(np.linspace(-100, 100, V))
breathing = breathing_motion(V, amplitude_mm=5.0, n_cycles=4)
DEFAULT = {"n_pins": 4, "spread": 10.0, "noise": 0.5, "pin_motion": 0.0}


def rms(x):
    return np.sqrt(np.mean(x ** 2))


def one_run(seed, n_pins, spread, noise, pin_motion):
    """pin_motion: fraction of the breathing that the pins also follow."""
    rng = np.random.default_rng(seed)
    wobble = smooth_wobble(V, 5.0, rng)
    pins = random_pins(n_pins, spread, rng)
    uv_dev = simulate_scan(X, geo, alphas, wobble, breathing, noise, rng)
    uv_pin = simulate_scan(pins, geo, alphas, wobble, pin_motion * breathing, noise, rng)
    s, b, _ = separate(dev.keypoints_D, uv_dev, geo, alphas,
                       pins - pins.mean(axis=0), uv_pin)
    return (rms(s[:, 0] - wobble[:, 0]), rms(s[:, 1] - wobble[:, 1]),
            rms(b - breathing), rms(wobble[:, 1]))


sweeps = {"n_pins": [1, 2, 4, 8], "spread": [3.0, 10.0, 25.0],
          "noise": [0.25, 0.5, 1.0, 2.0], "pin_motion": [0.0, 0.05, 0.1, 0.2, 0.5]}
rows, curves = [], {}
print(f"{'setting':<12}{'value':>7}{'du [px]':>10}{'dv [px]':>10}{'breath [mm]':>13}{'zero dv':>10}")
for key, values in sweeps.items():
    curves[key] = []
    for value in values:
        cfg = {**DEFAULT, key: value}
        m = np.median([one_run(seed, **cfg) for seed in range(SEEDS)], axis=0)
        rows.append([key, value, *m])
        curves[key].append(m[1])
        print(f"{key:<12}{value:>7}{m[0]:>10.3f}{m[1]:>10.3f}{m[2]:>13.3f}{m[3]:>10.3f}", flush=True)
zero = rows[0][5]

with open("results/g_sweeps.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["setting", "value", "du_px", "dv_px", "breathing_mm", "guess_zero_dv_px"])
    w.writerows(rows)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, key, label in zip(axes, ["n_pins", "noise", "pin_motion"],
                          ["number of static pins", "keypoint noise [px]",
                           "pin motion / device motion"]):
    ax.plot(sweeps[key], curves[key], "o-", label="measured")
    ax.set_xlabel(label)
    ax.set_ylabel("vertical wobble error [px]")
    ax.set_ylim(bottom=0)
axes[0].plot(sweeps["n_pins"], 0.5 / np.sqrt(sweeps["n_pins"]), "k--", label="noise / sqrt(pins)")
axes[1].plot(sweeps["noise"], np.array(sweeps["noise"]) / 2, "k--", label="noise / sqrt(4)")
axes[2].axhline(zero, color="k", ls="--", label="guess zero")
for ax in axes:
    ax.legend()
plt.tight_layout()
plt.savefig("results/g_sweeps.png", dpi=150)
plt.show()