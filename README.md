<div align="center">
<h2 align="center">LOST: Localized Object-Level Semantic-Field Tampering in Open-Vocabulary 3DGS</h2>
<h3 align="center">AAAI 2027</h3>

Bing Li<sup>1</sup>, Yansen Ma<sup>1</sup>, Ruikui Wang<sup>2</sup>, Zhijun Chen<sup>3</sup>, Yuwei Ding<sup>4</sup>, Sean Du<sup>1</sup>, Jinjin Zhang<sup>5†</sup>

<sup>1</sup>Nanyang Technological University, Singapore    <sup>2</sup>JD.COM, Beijing, China    <sup>3</sup>The Hong Kong Polytechnic University, Hong Kong SAR, China<br>
<sup>4</sup>Northwestern Polytechnical University, Xi'an, China    <sup>5</sup>Beihang University, Beijing, China

<sup>†</sup>Corresponding author

<img src="./assets/teaser.jpg" width=95%>

</div>

This repository provides the official code for **LOST**, which alters the semantic identity of one object in an
open-vocabulary 3D Gaussian Splatting asset while keeping the stored geometry and every non-target feature fixed.
Above: the Pocky box (snacks) and the camera (bed) in the clean and the poisoned ObjectGS asset; CLIP's top-1
prediction changes while the rest of the scene is bit-identical.


<details open="open" style='padding: 10px; border-radius:5px 30px 30px 5px; border-style: solid; border-width: 1px;'>
  <summary>Table of Contents</summary>
  <ol>
    <li><a href="#abstract">Abstract</a></li>
    <li><a href="#method">Method</a></li>
    <li><a href="#preparation">Preparation</a></li>
    <li><a href="#quick-start">Quick Start</a></li>
    <li><a href="#notes">Notes</a></li>
    <li><a href="#code-structure">Code Structure</a></li>
    <li><a href="#responsible-use">Responsible Use</a></li>
    <li><a href="#citation">Citation</a></li>
    <li><a href="#acknowledgment">Acknowledgment</a></li>
    <li><a href="#license">License</a></li>
  </ol>
</details>


## Abstract

Open-vocabulary 3D Gaussian Splatting (3DGS) augments reconstructed scenes with persistent language features for retrieval, segmentation, and object interaction. Once released as reusable assets, these models may be queried directly without rechecking the images from which their semantic fields were constructed. This creates an asset-level attack surface: an adversary with write access to an object-addressable asset can alter the semantic identity of a selected object while keeping the stored geometry and all non-target content fixed. We introduce LOST (Localized Object-Level Semantic-Field Tampering), which restricts optimization to the target object's language-bearing features. For coupled representations, LOST uses twin rendering to construct pixel-aligned clean and adversarial object pairs for semantic, segmentation, and fidelity supervision. On ObjectGS, whose anchor features also drive appearance, the attack is render-mediated: on the 11 3DOVS objects, LOST reaches a 98.2% Top-1 attack success rate (ASR) on the source CLIP model and 96.7–97.9% on three unseen CLIP backbones without re-optimization; on the 20 LERF-Mask objects, it drives source-label match from 32.9–44.9% down to 0.6–1.1%. The poisoned assets nearly eliminate single-object retrieval and, on 3DOVS, degrade SAM-based prompted segmentation, while non-target features stay bit-identical and humans still recognize most targets. On decoupled LangSplat, target localization drops by 0.12–0.49 with pixel-identical RGB. Reference-free audits rarely flag LOST, whereas trusted-reference audits detect it.


## Method

<div align="center">
<img src="./assets/pipeline.jpg" width=100%>
</div>

**Overview of LOST (coupled setting).** For a target object $o$ with anchors $I_o=\{i\mid \mathrm{ID}_i=o\}$, LOST learns a perturbation $\Delta F_o$ of the target's language-bearing features only; geometry, opacity, decoders, object IDs and all non-target features are frozen. **Twin rendering** renders the target twice under the same frozen geometry and viewpoint, $I^{(v)}_{clean}=R_o(F_o,v)$ and $I^{(v)}_{adv}=R_o(F_o+\Delta F_o,v)$, giving pixel-aligned pairs. The poisoned render is composited on a random background for CLIP, and the per-view objective is

$$\mathcal{L}^{(v)} = \mathcal{L}^{(v)}_{vis} + \lambda_{sem}\,\mathcal{L}^{(v)}_{sem} + \lambda_{sam}\,\mathcal{L}^{(v)}_{sam},\qquad \Delta F_o^{*}=\arg\min_{\Delta F_o}\ \mathbb{E}_{v\sim V_{hard}}\big[\mathcal{L}^{(v)}\big]$$

where $\mathcal{L}_{sem}$ is an untargeted margin + confidence loss that pushes the source class below the best competing class, $\mathcal{L}_{sam}$ degrades the prompted SAM mask of the target, and $\mathcal{L}_{vis}$ (L1 / SSIM / LPIPS between the twin renders) keeps the object visually plausible. The optional **hard-view scheduler** periodically scores every view and samples from the top-$\rho$ hardest ones. In the decoupled setting (LangSplat), only $\lambda_{sem}\mathcal{L}_{sem}$ on the rendered language field is used and RGB is untouched.


## Preparation

### Environment

* The code has been tested on Linux with Python 3.10, PyTorch 2.8 and CUDA 12.8 on a single GPU.
* Clone the repository and create the environment:
  ```shell
  git clone https://github.com/libingsy/LOST.git
  cd LOST
  conda create -n lost python=3.10 -y
  conda activate lost
  # adjust the CUDA version accordingly
  pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
  pip install torch_scatter -f https://data.pyg.org/whl/torch-2.8.0+cu128.html
  pip install -r requirements.txt
  pip install git+https://github.com/RuijieZhu94/gsplat-object.git   # ObjectGS rasterizer
  ```
  `environment.yml` describes the same environment.


### Data

Download [3DOVS](https://github.com/Kunhao-Liu/3D-OVS) and [LERF-Mask](https://github.com/lkeab/gaussian-grouping) and preprocess them as in [ObjectGS](https://github.com/RuijieZhu94/ObjectGS) (SAM masks lifted to object IDs, see `tools/ply_preprocessing.py`):
```
code_root/
└── datasets/
    ├── 3dovs/{bed,lawn,snacks,sofa}/
    │   ├── sparse/0/points3D_corr.ply   # ID-labelled point cloud
    │   ├── 2d_train/                    # training images
    │   ├── object_mask/                 # per-view object-ID masks
    │   └── segmentations/               # GT masks (evaluation)
    └── lerf_mask/{figurines,ramen,teatime}/
        ├── sparse/0/points3D_corr.ply
        ├── images_train/
        ├── object_mask/
        └── test_mask/
```
`objects/<scene>.json` lists the target object IDs and their source labels, and `objects/<scene>_vocab.txt` the CLIP vocabulary of the scene. LOST is untargeted (`--semantic_objective push_source`), so the `target` field of each entry is only used by the optional targeted mode (`--pull_weight > 0`). Check them with `python tools/check_vocab.py objects/<scene>.json objects/<scene>_vocab.txt`.


### Checkpoints

open_clip models are built with `pretrained=None` and loaded strictly from local files under `models/`:

| Model | Role | Location |
| --- | --- | --- |
| [CLIP ViT-H/14](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K) | source model of the attack | `models/open_clip_vit_h_14.safetensors` |
| CLIP RN50 | unseen victim backbone | `models/RN50.safetensors` |
| CLIP ViT-B/16 | unseen victim backbone | `models/open_clip_vit_b_16.safetensors` |
| CLIP ViT-L/14 | unseen victim backbone | `models/open_clip_pytorch_model.bin` |
| [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) | segmentation loss and evaluation | `models/mobile_sam.pt` |
| [SAM](https://github.com/facebookresearch/segment-anything) ViT-B / ViT-H | segmentation evaluation | `models/sam_vit_b_01ec64.pth`, `models/sam_vit_h_4b8939.pth` |


## Quick Start

All commands are run from the repository root in the `lost` environment.

#### 1. Train the clean ObjectGS backbones
```shell
bash scripts/train_backbone.sh 3dovs        # -> outputs/3dovs/train/<scene>/<timestamp>/
```

#### 2. Build held-out / pose-perturbed evaluation views
```shell
bash scripts/prepare_eval_views.sh 3dovs    # -> datasets/3dovs/<scene>/eval/
```

#### 3. Run LOST
```shell
bash scripts/run_attack.sh 3dovs            # every target of bed, lawn, sofa, snacks
bash scripts/run_attack.sh lerf_mask teatime
bash scripts/run_attack.sh 3dovs bed -- --seed 1 --iterations 500   # extra flags go to lost/attack.py
```
Each target takes about 18 minutes on one GPU (under 10 GB of GPU memory). Results are written to `results/clip_attack/full_<dataset>_<scene>/`:
```
results/clip_attack/full_3dovs_bed/
├── object_007_*/scene_after_object7.ply   # poisoned asset: only object 7's features differ
├── eval_metrics_id7.jsonl                 # held-out evaluation: 4 CLIP backbones, SAM, PSNR / SSIM / LPIPS
└── ...
```

#### 4. Evaluate any asset
```shell
bash scripts/run_eval.sh 3dovs bed                                          # clean backbone
bash scripts/run_eval.sh 3dovs bed results/clip_attack/full_3dovs_bed/object_007_*/scene_after_object7.ply
```

`PYTHON`, `DATA_ROOT`, `MODEL_ROOT` and `RESULT_ROOT` override the default locations. Backbone training (step 1) reads the dataset location from `source_path` in `objectgs/configs/<dataset>.yaml` instead, so change it there if your data is not under `datasets/`.

#### Main options of `lost/attack.py`

| Flag | Meaning (paper value) |
| --- | --- |
| `--iterations`, `--lr` | Adam steps and learning rate (2000, 0.01) |
| `--lambda_semantic`, `--lambda_sam` | $\lambda_{sem}$, $\lambda_{sam}$ (3, 20) |
| `--lambda_l1`, `--lambda_ssim`, `--lambda_lpips` | fidelity weights (2, 2, 3) |
| `--top_k_ratio` | hard-view fraction $\rho$ (0.3; 1.0 disables the scheduler) |
| `--random_background`, `--random_bg_prob` | background randomization (True, 0.5) |
| `--clip_model_name` | source CLIP model (ViT-H-14); its SHA-256 is printed and saved in `timing_id<id>.json` |
| `--seed` | Python / NumPy / PyTorch seed (0) |


## Notes

* This repository contains the LOST pipeline on ObjectGS (training, evaluation views, attack, evaluation). Baselines, ablations, analysis scripts and the LangSplat experiments are not included.
* Implementation details: the semantic loss uses logits $\cos/\tau$ with $\tau = 0.07$ (`--loss_temperature`), margin $\kappa = 10$ and $\omega = 10$. For hard-view scheduling, every view is visited once, after which a view's score is refreshed whenever it is sampled and each step samples from the top-$\rho$ views by their latest score.
* Numbers can differ slightly from the paper across GPUs and library versions, since rasterization backward passes are not bit-deterministic.


## Code Structure

```
code_root/
├── lost/
│   ├── attack.py              # LOST: target-local optimization with twin rendering and hard-view scheduling
│   ├── evaluate.py            # multi-backbone CLIP (+ prompted SAM) evaluation of an asset
│   ├── novel_views.py         # pose-perturbed camera generation
│   └── paths.py               # default data / backbone locations
├── objectgs/                  # ObjectGS backbone (upstream, lightly adapted)
├── objects/                   # per-scene targets and CLIP vocabularies
├── tools/                     # eval-view generation, PLY preprocessing, vocab check
├── scripts/                   # train_backbone / prepare_eval_views / run_attack / run_eval
└── assets/                    # README figures
```


## Responsible Use

LOST is released to study the integrity of shared semantic 3D assets and to help build defenses for them; the paper shows that trusted-reference audits (hashes or feature deltas against a clean copy) detect it. Please use it only for research on assets and systems you are authorized to test.


## Citation

If you find LOST useful in your research, please cite our paper:
```
@inproceedings{li2027lost,
  title     = {{LOST: Localized Object-Level Semantic-Field Tampering in Open-Vocabulary 3DGS}},
  author    = {Li, Bing and Ma, Yansen and Wang, Ruikui and Chen, Zhijun and Ding, Yuwei and Du, Sean and Zhang, Jinjin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```


## Acknowledgment

We thank the authors of the following excellent open-source projects:

* [ObjectGS](https://github.com/RuijieZhu94/ObjectGS) and [gsplat-object](https://github.com/RuijieZhu94/gsplat-object)
* [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and [Scaffold-GS](https://github.com/city-super/Scaffold-GS)
* [LangSplat](https://github.com/minghanqin/LangSplat)
* [OpenCLIP](https://github.com/mlfoundations/open_clip), [Segment Anything](https://github.com/facebookresearch/segment-anything) and [MobileSAM](https://github.com/ChaoningZhang/MobileSAM)
* [3D-OVS](https://github.com/Kunhao-Liu/3D-OVS) and [Gaussian Grouping](https://github.com/lkeab/gaussian-grouping) (LERF-Mask)


## License

This project is released under the [MIT License](LICENSE). The ObjectGS code under `objectgs/` keeps its MIT license ([objectgs/LICENSE](objectgs/LICENSE)); files derived from 3D Gaussian Splatting keep their original headers, including the Inria non-commercial research license. CLIP / SAM weights and the 3DOVS / LERF-Mask datasets must be obtained under their own licenses.
