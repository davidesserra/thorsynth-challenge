#!/usr/bin/env bash
# Registration with elastix CLI, then transformix.
#
# Fixed  = MRI (N4)
# Moving = CT Br40 (clipped, table removed)
# Same transforms applied to Bl60 and CT body mask.
#
# Resampled CTs: if 02a_antialias.py has written ct_br40_tx.nii.gz / ct_bl60_tx.nii.gz in
# <case_work_dir>, transformix uses those (anti-aliased, Bl60 from its native grid).
# Otherwise it falls back to ct_br40_clip.nii.gz and the Bl60 file given as argument.
# elastix always registers ct_br40_clip.nii.gz (the transform does not depend on 02a).
#
# Usage:
#   bash scripts/organizers/02_register.sh <case_work_dir> [ct_bl60.nii.gz]
#
# Env:
#   RIGID_ONLY=1   — rigid only (default; matches the training release). 0 = rigid + B-spline.
#   FORCE=1        — redo elastix even if TransformParameters exist.
#   BSPLINE=path   — override B-spline parameter file (ignored if RIGID_ONLY=1)
#
# case_work_dir must contain the output of 01_prepare.py.
# Requires elastix and transformix on PATH.
set -euo pipefail

P="$(cd "$1" && pwd)"
CT_BL60="${2:-}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PAR="$ROOT/configs/elastix"
BSPLINE="${BSPLINE:-$PAR/bspline_synthrad_TH.txt}"
RIGID_ONLY="${RIGID_ONLY:-1}"

mkdir -p "$P/reg" "$P/out"

if [[ ! -f "$P/mri_n4.nii.gz" || ! -f "$P/ct_br40_clip.nii.gz" ]]; then
  echo "Missing prepare outputs in $P (need mri_n4.nii.gz and ct_br40_clip.nii.gz)" >&2
  exit 1
fi

# CT inputs for transformix (see header)
CT_BR40_TX="$P/ct_br40_clip.nii.gz"
[[ -f "$P/ct_br40_tx.nii.gz" ]] && CT_BR40_TX="$P/ct_br40_tx.nii.gz"
[[ -f "$P/ct_bl60_tx.nii.gz" ]] && CT_BL60="$P/ct_bl60_tx.nii.gz"
echo "transformix inputs: Br40=$(basename "$CT_BR40_TX") Bl60=${CT_BL60:+$(basename "$CT_BL60")}"

# ---------- elastix ----------
if [[ "$RIGID_ONLY" == "1" ]]; then
  DONE_MARKER="$P/reg/TransformParameters.0.txt"
  SKIP_OK=0
  if [[ -f "$DONE_MARKER" && ! -f "$P/reg/TransformParameters.1.txt" && "${FORCE:-0}" != "1" ]]; then
    SKIP_OK=1
  fi
  # also skip if full rig+def already present and FORCE off — still re-run if we want rigid-only clean
  if [[ "$SKIP_OK" == "1" ]]; then
    echo "Rigid registration already present in $P/reg — skipping elastix (FORCE=1 to redo)"
  else
    # clear old deformable outputs if switching to rigid-only
    rm -f "$P/reg/TransformParameters.1.txt" "$P/reg/TransformParameters.1.labels.txt"
    elastix \
      -f     "$P/mri_n4.nii.gz" \
      -m     "$P/ct_br40_clip.nii.gz" \
      -fMask "$P/mri_body.nii.gz" \
      -mMask "$P/ct_body.nii.gz" \
      -p "$PAR/rigid.txt" \
      -out "$P/reg"
  fi
  VERSIONS=(rig)
else
  if [[ -f "$P/reg/TransformParameters.1.txt" && "${FORCE:-0}" != "1" ]]; then
    echo "Registration already present in $P/reg — skipping elastix (FORCE=1 to redo)"
  else
    elastix \
      -f     "$P/mri_n4.nii.gz" \
      -m     "$P/ct_br40_clip.nii.gz" \
      -fMask "$P/mri_body.nii.gz" \
      -mMask "$P/ct_body.nii.gz" \
      -p "$PAR/rigid.txt" \
      -p "$BSPLINE" \
      -out "$P/reg"
  fi
  VERSIONS=(rig def)
fi

# ---------- label-safe transform parameter copies ----------
for v in "${VERSIONS[@]}"; do
  k=0
  [[ "$v" == "def" ]] && k=1
  sed -e 's/(FinalBSplineInterpolationOrder [0-9])/(FinalBSplineInterpolationOrder 0)/' \
      -e 's/(DefaultPixelValue [-0-9.]*)/(DefaultPixelValue 0)/' \
      -e 's/(ResultImagePixelType "[a-z ]*")/(ResultImagePixelType "unsigned char")/' \
      "$P/reg/TransformParameters.$k.txt" > "$P/reg/TransformParameters.$k.labels.txt"
done

# ---------- transformix ----------
for v in "${VERSIONS[@]}"; do
  k=0
  [[ "$v" == "def" ]] && k=1
  TP="$P/reg/TransformParameters.$k.txt"
  TPL="$P/reg/TransformParameters.$k.labels.txt"

  rm -rf "$P/tx"
  mkdir -p "$P/tx"
  if [[ "$v" == "def" ]]; then
    transformix -in "$CT_BR40_TX" -tp "$TP" -out "$P/tx" -jac all > /dev/null
    mv "$P/tx/spatialJacobian.nii.gz" "$P/out/jacobian.nii.gz"
  else
    transformix -in "$CT_BR40_TX" -tp "$TP" -out "$P/tx" > /dev/null
  fi
  mv "$P/tx/result.nii.gz" "$P/out/ct_br40_${v}.nii.gz"

  if [[ -n "$CT_BL60" ]]; then
    rm -rf "$P/tx"
    mkdir -p "$P/tx"
    transformix -in "$CT_BL60" -tp "$TP" -out "$P/tx" > /dev/null
    mv "$P/tx/result.nii.gz" "$P/out/ct_bl60_${v}.nii.gz"
  fi

  rm -rf "$P/tx"
  mkdir -p "$P/tx"
  transformix -in "$P/ct_body.nii.gz" -tp "$TPL" -out "$P/tx" > /dev/null
  mv "$P/tx/result.nii.gz" "$P/out/ct_body_${v}.nii.gz"
done
rm -rf "$P/tx"

if [[ "$RIGID_ONLY" == "1" ]]; then
  echo "Registration done: $P/out (rigid ONLY on native MRI grid)"
else
  echo "Registration done: $P/out (rig + def on native MRI grid)"
fi
