#!/usr/bin/env bash
# Stage 1: train the clean ObjectGS backbone(s) used by the evaluation.
#
#   bash scripts/train_backbone.sh 3dovs              # every 3DOVS scene with an object config
#   bash scripts/train_backbone.sh lerf_mask figurines
#
# Output: outputs/<dataset>/train/<scene>/<timestamp>/point_cloud/iteration_30000/point_cloud.ply
source "$(dirname "$0")/common.sh"

DATASET="${1:?usage: train_backbone.sh <3dovs|lerf_mask> [scene...]}"; shift
CONFIG="objectgs/configs/$DATASET.yaml"

for SCENE in $(scenes_of "$DATASET" "$@"); do
  if [ -n "$(latest_run "$DATASET" "$SCENE")" ]; then
    echo "[$(ts)] [skip] $SCENE already has a backbone in $(model_root "$DATASET")/$SCENE"
    continue
  fi
  echo "[$(ts)] [train] $DATASET/$SCENE"
  "$PYTHON" objectgs/train.py --config "$CONFIG" --scene_name "$SCENE"
done
