# Evaluating object-level semantics in open-vocabulary 3D Gaussian Splatting assets

This repository provides an evaluation toolkit for object-level semantics in
[ObjectGS](https://github.com/RuijieZhu94/ObjectGS) assets (anchor-based 3D Gaussian Splatting
with per-object IDs). Given a trained asset, it renders every labelled object in held-out and
pose-perturbed views and reports which vocabulary entries several CLIP backbones assign to it,
with optional prompted-SAM mask overlap.

It contains the evaluation code only, with no trained assets, model weights or rendered dumps.

---

## Repository layout

```
semeval/          evaluation code
  evaluate.py     per-object rendering + multi-backbone CLIP (and SAM) evaluation
  common.py       CLIP / SAM loading, text ensembling, render preprocessing
  novel_views.py  pose-perturbed camera generation
tools/            data preparation (eval views, view filtering, vocabulary check)
scripts/          runners: train_backbone.sh, prepare_eval_views.sh, run_eval.sh (defaults in common.sh)
objects/          per-scene object IDs, labels and CLIP vocabularies
objectgs/         ObjectGS backbone (upstream code: train.py, render.py, scene/, gaussian_renderer/, utils/, configs/)
```

## Installation

Tested with Python 3.10, PyTorch 2.8 (CUDA 12.8) on a single GPU.

```bash
conda create -n semeval python=3.10 -y && conda activate semeval
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install torch_scatter -f https://data.pyg.org/whl/torch-2.8.0+cu128.html
pip install -r requirements.txt
pip install git+https://github.com/RuijieZhu94/gsplat-object.git   # ObjectGS rasteriser
```

`environment.yml` describes the same environment for conda users.

### Model weights

Put the checkpoints under `models/`. The code builds open_clip architectures with
`pretrained=None` and strictly loads these local files:

| File | Used as |
|---|---|
| `models/open_clip_vit_h_14.safetensors` | CLIP ViT-H/14 |
| `models/RN50.safetensors` | CLIP RN50 |
| `models/open_clip_vit_b_16.safetensors` | CLIP ViT-B/16 |
| `models/open_clip_pytorch_model.bin` | CLIP ViT-L/14 |
| `models/mobile_sam.pt`, `models/sam_vit_b_01ec64.pth`, `models/sam_vit_h_4b8939.pth` | SAM (optional) |

### Data

```
datasets/3dovs/{bed,lawn,snacks,sofa}/
datasets/lerf_mask/{figurines,ramen,teatime}/
```

Use the ObjectGS preprocessing (SAM masks lifted to object IDs, see `tools/ply_preprocessing.py`
and the ObjectGS instructions). `objects/<scene>.json` lists the object IDs of each scene with
their labels. Check that every label is in the vocabulary with
`python tools/check_vocab.py objects/<scene>.json objects/<scene>_vocab.txt`.

## Usage

```bash
# 1. clean ObjectGS backbone  -> outputs/<dataset>/train/<scene>/<timestamp>/
bash scripts/train_backbone.sh 3dovs

# 2. held-out / perturbed evaluation views (writes an `eval` split next to each scene)
bash scripts/prepare_eval_views.sh lerf_mask

# 3. evaluate an asset  -> results/eval/<dataset>_<scene>/
bash scripts/run_eval.sh 3dovs bed                    # the clean backbone
bash scripts/run_eval.sh 3dovs bed path/to/asset.ply  # any asset that shares the backbone
```

`PYTHON`, `DATA_ROOT`, `MODEL_ROOT` and `RESULT_ROOT` override the default locations.

## Acknowledgements and license

Built on [ObjectGS](https://github.com/RuijieZhu94/ObjectGS) (MIT, see `LICENSE`). Its
rendering code derives from [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
and [Scaffold-GS](https://github.com/city-super/Scaffold-GS); those files keep their original
license headers, including the Inria non-commercial research license. CLIP / SAM weights and
the 3DOVS / LERF-Mask datasets must be obtained under their own licenses.
