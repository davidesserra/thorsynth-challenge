# ThorSynth

Code for the [ThorSynth](https://thorsynth.github.io/) challenge (ISBI 2027): synthetic thoracic CT from 3T Dixon MRI, with two photon-counting CT targets (Br40 soft-tissue kernel, Bl60 lung kernel).

This repository makes the challenge data preparation and evaluation transparent and reproducible.

## For participants

You do **not** need to run anything in this repository to take part: the training pairs are released already aligned.

1. **Get the data** — see the [challenge website](https://thorsynth.github.io/).
2. **Understand the data** — what each file contains and how the pairs were built: [`preprocessing/README.md`](preprocessing/README.md#released-training-data).
3. **Optional: use your own registration** — the pairs are rigidly aligned; you may deform them with any method. An elastix example and practical notes: [`preprocessing/README.md`](preprocessing/README.md#using-your-own-registration).
4. **Check your submission** — every synthetic CT must have the same geometry as its input MRI:

   ```bash
   pip install -e preprocessing
   python preprocessing/scripts/participants/check_submission_geometry.py \
     --sct /path/to/sCT.nii.gz --mri /path/to/input_mri.nii.gz
   ```

5. **Metrics (reference)** — Codabench ranking uses MAE, |ME| and SSIM (plus report-only PSNR / Pearson). See [`metrics/README.md`](metrics/README.md) and the [Codabench page](https://www.codabench.org/competitions/18768/).

## Contents

| Path | Contents |
|------|----------|
| [`preprocessing/`](preprocessing/) | How the training pairs were built (rigid CT→MRI registration on the native MRI grid), deformable registration example for participants, elastix parameter files, submission geometry checker |
| [`metrics/`](metrics/) | Reference metric implementations (MAE, ME, SSIM; PSNR/Pearson report-only; ROI mean/percentiles) |
| [`evaluation/`](evaluation/) | Dual-DIR scoring harness and RankThenMean ranking (Codabench-oriented; no private GT shipped) |

## Contact

Organisers: S-RACE San Raffaele AI Centre / IRCCS San Raffaele, Milan.
Challenge website: [thorsynth.github.io](https://thorsynth.github.io/).

## Acknowledgements

The deformable elastix parameters are adapted from [SynthRAD2025](https://github.com/SynthRAD2025/preprocessing). Image-metric helpers were adapted from SynthRAD2025/metrics and rewritten to match the ThorSynth Codabench specification.

## License

GNU GPL v3, see [`LICENSE`](LICENSE).
