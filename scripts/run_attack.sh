#!/usr/bin/env bash
# Stage 3: LOST attack. One poisoned asset per target object listed in objects/<scene>.json.
#
#   bash scripts/run_attack.sh 3dovs                 # bed lawn sofa snacks
#   bash scripts/run_attack.sh lerf_mask figurines
#
# Needs the clean backbone (scripts/train_backbone.sh) and the eval views (scripts/prepare_eval_views.sh).
# Output: $RESULT_ROOT/clip_attack/full_<dataset>_<scene>/
#           object_<id>_*/scene_after_object<id>.ply     poisoned asset (only the target's features differ)
#           eval_metrics_id<id>.jsonl                    held-out evaluation (all CLIP backbones, SAM)
# Extra flags after `--` are passed to lost/attack.py, e.g.  -- --seed 1 --iterations 500
source "$(dirname "$0")/common.sh"

DATASET="${1:?usage: run_attack.sh <3dovs|lerf_mask> [scene...] [-- extra attack flags]}"; shift
SCENES=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do SCENES+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
EXTRA=("$@")

read -r -a SCENES <<< "$(scenes_of "$DATASET" "${SCENES[@]}")"
check_configs "${SCENES[@]}"

for SCENE in "${SCENES[@]}"; do
  RUN="$(latest_run "$DATASET" "$SCENE")"
  [ -n "$RUN" ] || { echo "[$(ts)] [skip] $SCENE: no backbone under $(model_root "$DATASET")"; continue; }
  PLY="$(latest_ply "$RUN")"
  [ -n "$PLY" ] || { echo "[$(ts)] [skip] $SCENE: no point_cloud.ply in $RUN"; continue; }
  OUT="$RESULT_ROOT/clip_attack/full_${DATASET}_${SCENE}"
  mkdir -p "$OUT"
  echo "[$(ts)] [attack] $DATASET/$SCENE  backbone=$RUN"
  # Paper recipe: Adam 2000 it, lr 0.01, hard-view top 30%, lambda_sem 3, lambda_SAM 20, L1/SSIM/LPIPS 2/2/3,
  # random background p=0.5, source model CLIP ViT-H/14, seed 0.
  "$PYTHON" lost/attack.py \
    --model_path "$RUN" --input_ply "$PLY" \
    --source_path "$DATA_ROOT/$DATASET/$SCENE" \
    --attack_config_path "objects/$SCENE.json" --vocab_path "$(resolve_vocab "$SCENE")" \
    --output_dir "$OUT" \
    --semantic_model clip --siglip_path "" --clip_model_name ViT-H-14 \
    --iterations 2000 --lr 0.01 --save_every 200 \
    --top_k_ratio 0.3 --lambda_semantic 3.0 --loss_temperature 0.07 \
    --semantic_objective push_source --pull_weight 0.0 \
    --lambda_sam 20.0 --lambda_l1 2.0 --lambda_ssim 2.0 --lambda_lpips 3.0 \
    --random_background True --random_bg_prob 0.5 --random_bg_brightness 1.5 \
    --max_objects -1 --use_swanlab False --seed 0 \
    "${EXTRA[@]}" \
    || echo "[$(ts)] [FAIL] $DATASET/$SCENE"
done
