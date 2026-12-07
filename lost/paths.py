"""Default on-disk locations, relative to the repository root.

    datasets/<dataset>/<scene>/                       input scenes (3dovs, lerf_mask)
    outputs/<dataset>/train/<scene>/<timestamp>/      clean ObjectGS backbones (scripts/train_backbone.sh)
    results/                                          LOST runs and analyses
    models/                                           CLIP / SAM checkpoints

Set OUTPUT_ROOT to read clean backbones from somewhere other than ./outputs.
"""
import glob
import hashlib
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", "outputs")

SCENES_3DOVS = ("bed", "lawn", "sofa", "snacks")
SCENES_LERF = ("figurines", "ramen", "teatime")


def dataset_of(scene):
    return "lerf_mask" if scene in SCENES_LERF else "3dovs"


def latest_run(scene, dataset=None):
    """Newest timestamped backbone run of ``scene`` (same rule as scripts/common.sh: latest_run)."""
    dataset = dataset or dataset_of(scene)
    root = os.path.join(OUTPUT_ROOT, dataset, "train", scene)
    runs = [d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d)]
    if not runs:
        raise FileNotFoundError(f"no trained backbone under {root}; run scripts/train_backbone.sh {dataset} {scene}")
    return max(runs, key=os.path.getmtime)


_SHA256_CACHE = {}


def file_sha256(path, chunk_size=1 << 20):
    """SHA-256 of a checkpoint file (cached per absolute path), used to record exactly which weights a run used."""
    key = os.path.abspath(path)
    if key not in _SHA256_CACHE:
        h = hashlib.sha256()
        with open(key, "rb") as f:
            for chunk in iter(lambda: f.read(chunk_size), b""):
                h.update(chunk)
        _SHA256_CACHE[key] = h.hexdigest()
    return _SHA256_CACHE[key]
