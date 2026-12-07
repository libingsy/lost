#!/usr/bin/env bash
# Shared settings for the runners in scripts/. Source this file; do not execute it.
#
# Environment overrides:
#   PYTHON       python executable                      (default: python)
#   DATA_ROOT    dataset root                           (default: datasets)
#   MODEL_ROOT   root of clean ObjectGS backbones       (default: outputs/<dataset>/train)
#   RESULT_ROOT  where attack / evaluation outputs go       (default: results)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python}"
DATA_ROOT="${DATA_ROOT:-datasets}"
RESULT_ROOT="${RESULT_ROOT:-results}"

ts() { date +"%Y-%m-%d %H:%M:%S"; }

# model_root <dataset>
model_root() { echo "${MODEL_ROOT:-outputs/$1/train}"; }

# latest_run <dataset> <scene>  -> newest timestamped backbone run dir (or empty)
latest_run() {
  ls -td "$(model_root "$1")/$2"/*/ 2>/dev/null | head -1 | sed 's:/*$::' || true
}

# latest_ply <run_dir>  -> point_cloud.ply of the last saved iteration (or empty)
latest_ply() {
  ls -d "$1"/point_cloud/iteration_*/point_cloud.ply 2>/dev/null | sort -V | tail -1 || true
}

# resolve_vocab <scene>  -> objects/<scene>_vocab.txt | objects/<scene>.txt | ImageNet fallback
resolve_vocab() {
  local v
  for v in "objects/$1_vocab.txt" "objects/$1.txt" "objects/imagenet_vocab.txt"; do
    [ -f "$v" ] && { echo "$v"; return 0; }
  done
  return 1
}

# scenes_of <dataset> [scene...]  -> the given scenes, or every scene with an object config
scenes_of() {
  local ds="$1"; shift
  if [ $# -gt 0 ]; then echo "$@"; return; fi
  local d out=()
  for d in "$DATA_ROOT/$ds"/*/; do
    d="$(basename "$d")"
    [ -f "objects/$d.json" ] && out+=("$d")
  done
  echo "${out[@]}"
}

# check_configs <scene...>  -> verify every source/target label is in the vocabulary
check_configs() {
  local s ok=true
  for s in "$@"; do
    "$PYTHON" tools/check_vocab.py "objects/$s.json" "$(resolve_vocab "$s")" || ok=false
  done
  $ok || { echo "[error] vocabulary check failed; fix objects/*.json first" >&2; exit 1; }
}
