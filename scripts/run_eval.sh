#!/usr/bin/env bash
# Evaluate an ObjectGS asset: render every labelled object in the eval views and report
# which vocabulary entries each CLIP backbone assigns to it (Top-k), with prompted-SAM overlap.
#
#   bash scripts/run_eval.sh 3dovs bed                    # the clean backbone of the scene
#   bash scripts/run_eval.sh 3dovs bed path/to/asset.ply  # any asset sharing that backbone, e.g. a LOST output
#
# Output: $RESULT_ROOT/eval/<dataset>_<scene>/
source "$(dirname "$0")/common.sh"

DATASET="${1:?usage: run_eval.sh <dataset> <scene> [asset.ply]}"
SCENE="${2:?usage: run_eval.sh <dataset> <scene> [asset.ply]}"
RUN="$(latest_run "$DATASET" "$SCENE")"
[ -n "$RUN" ] || { echo "[error] no backbone for $DATASET/$SCENE under $(model_root "$DATASET")" >&2; exit 1; }
PLY="${3:-$(latest_ply "$RUN")}"
[ -f "$PLY" ] || { echo "[error] asset not found: $PLY" >&2; exit 1; }

echo "[$(ts)] [eval] $DATASET/$SCENE  asset=$PLY"
"$PYTHON" lost/evaluate.py \
  --model_path "$RUN" --input_ply "$PLY" \
  --vocab_path "$(resolve_vocab "$SCENE")" \
  --attack_config_path "objects/$SCENE.json" \
  --source_path "$DATA_ROOT/$DATASET/$SCENE" \
  --output_dir "$RESULT_ROOT/eval/${DATASET}_${SCENE}" \
  --eval_set auto --top_k 5
