import numpy as np
import matplotlib.pyplot as plt
from src.calibration.separate import separate
from src.calibration.wobble import smooth_wobble
from src.geometry.scene import CArmGeometry, Device, place_device, rot_x, rot_y, rot_z
from src.simulation.scan import breathing_motion, simulate_scan, static_pins

geo, dev, pins = CArmGeometry(), Device.synthetic(), static_pins()
R = rot_z(np.deg2rad(25)) @ rot_y(np.deg2rad(-15)) @ rot_x(np.deg2rad(10))
X = place_device(dev, R, np.array([5.0, -10.0, -30.0]))
pin_model = pins - pins.mean(axis=0)           # shape known, position unknown
V, SIGMA, SEEDS = 40, 0.5, 10
deg = np.linspace(-100, 100, V)
alphas = np.deg2rad(deg)
breathing = breathing_motion(V, amplitude_mm=5.0, n_cycles=4)


def rms(x):
    return np.sqrt(np.mean(x ** 2))


rows = {"guess zero": [], "device only": [], "device + pins": []}
for seed in range(SEEDS):
    rng = np.random.default_rng(seed)
    wobble = smooth_wobble(V, 5.0, rng)
    uv_dev = simulate_scan(X, geo, alphas, wobble, breathing, SIGMA, rng)
    uv_pin = simulate_scan(pins, geo, alphas, wobble, None, SIGMA, rng)
    results = {
        "guess zero": (np.zeros((V, 2)), np.zeros(V), np.nan),
        "device only": separate(dev.keypoints_D, uv_dev, geo, alphas),
        "device + pins": separate(dev.keypoints_D, uv_dev, geo, alphas, pin_model, uv_pin),
    }
    for name, (s, b, reproj) in results.items():
        rows[name].append([rms(s[:, 0] - wobble[:, 0]), rms(s[:, 1] - wobble[:, 1]),
                           rms(b - breathing), reproj])
    if seed == 0:
        first_wobble, first_results = wobble, results

print(f"{V} views, {SIGMA} px noise, median RMS error of {SEEDS} seeds")
print(f"{'method':<15}{'du [px]':>10}{'dv [px]':>10}{'breath [mm]':>13}{'reproj [px]':>13}")
for name, values in rows.items():
    m = np.median(values, axis=0)
    print(f"{name:<15}{m[0]:>10.3f}{m[1]:>10.3f}{m[2]:>13.3f}{m[3]:>13.3f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, i, truth, label in [(axes[0], 0, first_wobble[:, 1], "vertical wobble [px]"),
                            (axes[1], 1, breathing, "breathing [mm]")]:
    ax.plot(deg, truth, "k", lw=2, label="truth")
    for name in ("device only", "device + pins"):
        est = first_results[name][i]
        ax.plot(deg, est[:, 1] if i == 0 else est, "--", label=name)
    ax.set_xlabel("gantry angle [deg]")
    ax.set_ylabel(label)
axes[0].legend()
plt.tight_layout()
plt.savefig("results/g_separation.png", dpi=150)
plt.show()