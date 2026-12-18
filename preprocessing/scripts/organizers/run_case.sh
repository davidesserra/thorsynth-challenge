#!/usr/bin/env bash
# Run prepare -> anti-alias -> register -> finalize for one case (generic paths).
#
# Default registration matches the public release: RIGID ONLY.
# Pass --deformable for rigid + B-spline (also writes final/def/).
#
# Usage:
#   bash scripts/organizers/run_case.sh \
#     --case-id CASE001 \
#     --mri /path/mri.nii.gz \
#     --ct-br40 /path/ct_br40.nii.gz \
#     --ct-bl60 /path/ct_bl60.nii.gz \
#     --output-root /path/to/preproc \
#     [--device gpu] [--deformable] [--no-antialias] [--no-ct-masking]
#
# Creates: <output-root>/<case-id>/work/ ... and final/rig/ [+ final/def/]
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
CASE_ID=""
MRI=""
CT_BR40=""
CT_BL60=""
OUTPUT_ROOT=""
DEVICE="gpu"
RIGID_ONLY=1
AA_FLAG=""
FIN_FLAG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --case-id) CASE_ID="$2"; shift 2 ;;
    --mri) MRI="$2"; shift 2 ;;
    --ct-br40) CT_BR40="$2"; shift 2 ;;
    --ct-bl60) CT_BL60="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --deformable) RIGID_ONLY=0; shift ;;
    --no-antialias) AA_FLAG="--no-antialias"; shift ;;
    --no-ct-masking) FIN_FLAG="--no-ct-masking"; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$CASE_ID" || -z "$MRI" || -z "$CT_BR40" || -z "$OUTPUT_ROOT" ]]; then
  echo "Required: --case-id --mri --ct-br40 --output-root" >&2
  exit 1
fi

WORK="$OUTPUT_ROOT/$CASE_ID/work"
mkdir -p "$WORK"

PY="${PYTHON_BIN:-python3}"

"$PY" "$HERE/01_prepare.py" \
  --mri "$MRI" \
  --ct-br40 "$CT_BR40" \
  --out "$WORK" \
  --device "$DEVICE"

"$PY" "$HERE/02a_antialias.py" --work "$WORK" ${CT_BL60:+--ct-bl60 "$CT_BL60"} $AA_FLAG

export RIGID_ONLY
if [[ -n "$CT_BL60" ]]; then
  bash "$HERE/02_register.sh" "$WORK" "$CT_BL60"
else
  bash "$HERE/02_register.sh" "$WORK"
fi

"$PY" "$HERE/03_finalize.py" --case "$WORK" $FIN_FLAG

echo "Case $CASE_ID ready:"
echo "  training candidates: $WORK/final/rig/"
if [[ "$RIGID_ONLY" == "0" ]]; then
  echo "  deformable pair:     $WORK/final/def/"
fi
