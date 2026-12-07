#!/usr/bin/env bash
# Stage 2: build held-out / pose-perturbed evaluation cameras for a dataset
# (writes an `eval` split next to each scene's images).
#
#   bash scripts/prepare_eval_views.sh lerf_mask                 # figurines ramen teatime
#   bash scripts/prepare_eval_views.sh 3dovs bed sofa
source "$(dirname "$0")/common.sh"

DATASET="${1:?usage: prepare_eval_views.sh <dataset> [scene...]}"; shift
if [ $# -eq 0 ] && [ "$DATASET" = "lerf_mask" ]; then set -- figurines ramen teatime; fi

for SCENE in $(scenes_of "$DATASET" "$@"); do
  SRC="$DATA_ROOT/$DATASET/$SCENE"
  [ -d "$SRC" ] || { echo "[skip] $SRC not found"; continue; }
  echo "[$(ts)] [eval-views] $SRC"
  "$PYTHON" tools/generate_eval_dataset.py \
    --source_path "$SRC" \
    --num_perturbations 1 --translation_std 0.05 --rotation_std 0.05 \
    --output_name eval
done
