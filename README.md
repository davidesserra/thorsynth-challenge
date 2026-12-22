# ThorSynth

Code for the [ThorSynth](https://thorsynth.github.io/) challenge (ISBI 2027): synthetic thoracic CT from 3T Dixon MRI, with two photon-counting CT targets (Br40 soft-tissue kernel, Bl60 lung kernel).

This repository makes the challenge data preparation transparent and reproducible.

## For participants

The training data are released in **native form**: the Dixon water MRI (full field of view), the Br40 CT and the Bl60 CT, each on its own grid, not aligned. This repository contains the organizers' recommended pipeline to build training pairs from them. Every step may be changed or skipped.

1. **Get the data:** see the [challenge website](https://thorsynth.github.io/). What each file contains: [`preprocessing/README.md`](preprocessing/README.md#released-data).
2. **Build training pairs:** crop (the same crop used for the validation and test MRIs), rigid alignment, anti-aliasing and resampling onto the MRI grid, optional deformable registration, masks: [`preprocessing/README.md`](preprocessing/README.md#recommended-pipeline).
3. **Restrict your loss to** `overlap_mask`**:** only voxels where a reference CT exists are evaluated. Why and how: [`preprocessing/README.md`](preprocessing/README.md#masks-and-loss). With your own registration: [`preprocessing/README.md`](preprocessing/README.md#using-your-own-registration).
4. **Check your submission:** every synthetic CT must have the same geometry as its input MRI:
   ```bash
     pip install -e preprocessing
     python preprocessing/scripts/participants/check_submission_geometry.py \
       --sct /path/to/sCT.nii.gz --mri /path/to/input_mri.nii.gz
   ```

## Contents

| Path                               | Contents                                                                                                                                                                                                    |
| ---------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`preprocessing/`](preprocessing/) | Recommended pipeline from the native images to training pairs (crop, rigid and optional deformable CT→MRI registration on the native MRI grid, masks), elastix parameter files, submission geometry checker |
| [`metrics/`](metrics/)             | Reference implementation of MAE, \|ME\|, SSIM and per-ROI scores on the MRI grid. PSNR and Pearson are computed as well, but they are report-only.                                                          |
| `evaluation/`                      | Scoring and ranking — *coming soon*                                                                                                                                                                         |

## Contact

Organisers: S-RACE San Raffaele AI Centre / IRCCS San Raffaele, Milan.
Challenge website: [thorsynth.github.io](https://thorsynth.github.io/).

## Acknowledgements

The deformable elastix parameters are adapted from [SynthRAD2025](https://github.com/SynthRAD2025/preprocessing).

## License

GNU GPL v3, see [`LICENSE`](LICENSE).
