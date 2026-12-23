# Gantry Wobble or Breathing?
Simulating C-arm geometry calibration from device keypoints

During a 3D C-arm scan, gantry wobble and patient breathing can move keypoints
in almost the same way. This project asks when the two can be separated.

**All data is synthetic. Nothing here is validated on a real C-arm.**

## Main result

![Sweeps](results/g_sweeps.png)

40 views over 200 degrees, 0.5 px keypoint noise, median RMS error of 10 seeds:

| Method | Vertical wobble [px] | Breathing [mm] | Reprojection [px] |
|---|---|---|---|
| Guess zero | 1.912 | 3.491 | - |
| Moving device only | 8.299 | 1.494 | 0.450 |
| Device + 4 static pins | **0.239** | **0.056** | 0.462 |

- **A low reprojection error does not prove the geometry is right.** The
  device-only fit matches the images but is worse than guessing zero wobble.
- **Static pins resolve the ambiguity.** The vertical error follows
  noise / sqrt(number of pins).
- **The pins must be nearly still.** In this setup, the wobble estimate becomes
  worse than guessing zero when pins follow about 13% of the device motion.
  This limit depends on the relative size of wobble and breathing.

![Separation](results/g_separation.png)

## Method

Pinhole model: `s [u, v, 1]^T = K [R | t] [X, Y, Z, 1]^T`, with the X-ray source
as camera centre. Nonlinear least squares minimises the reprojection error.

- **Known:** device and pin shapes, nominal geometry, view angles, breathing direction
- **Estimated:** device pose, pin pose, detector shift per view, breathing per view
- **Constraint:** wobble and breathing have zero mean over the scan

## Supporting experiments (1 px noise)

| Question | Result |
|---|---|
| How well does one view locate a device with known shape (PnP)? | 2.91 mm error along the beam, 0.12 mm sideways |
| Does the angle between two views matter? | 6.20 mm at 2 degrees, 0.26 mm at 90 degrees |

## Run it

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
python -m experiments.g_separation
python -m experiments.g_sweeps
```

On Mac/Linux, activate with `source .venv/bin/activate`. Projection and
triangulation are tested against OpenCV.

## Limitations

- Wobble is only a detector shift; real gantries also rotate and tilt.
- Breathing is a rigid 1D motion in a known direction.
- Noise is Gaussian: no outliers, missed keypoints or wrong matches.
- Geometry values are plausible, not Siemens specifications.
- Horizontal wobble errors were less consistent (0.26 to 0.53 px across pin
  counts) and need further study.

## Next steps

Robust fitting for detector outliers, uncertainty estimates, and an
angle-dependent gantry sag model.