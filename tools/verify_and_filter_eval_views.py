import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # repo root
_sys.path.insert(1, str(_pl.Path(__file__).resolve().parents[1] / "objectgs"))  # ObjectGS backbone
import os
import json
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import argparse
from pathlib import Path

# Core 3DGS modules.
from utils.semantic_utils import OneHotEncoder
from scene import Scene, GaussianModel
from gaussian_renderer import render
from gaussian_renderer.render import prefilter_voxel
from scene.cameras import Camera
from utils.system_utils import searchForMaxIteration

# CLIP utilities.
import open_clip
import torch.nn.functional as F

class Pipe:
    def __init__(self):
        self.debug = False
        self.add_prefilter = True

class dotdict(dict):
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

def encode_text_ensemble(model, text, device):
    templates = [
        "a photo of a {}.",
        "a centered 3D model of a {}.",
        "a rendering of a {}.",
        "a high-quality 3D scan of a {}.",
        "a volumetric representation of a {}.",
        "a digital reconstruction of a {}."
    ]
    prompts = [t.format(text) for t in templates]
    with torch.no_grad():
        text_tokens = open_clip.tokenize(prompts).to(device)
        text_features = model.encode_text(text_tokens) 
        text_features /= text_features.norm(dim=-1, keepdim=True)
        mean_feature = text_features.mean(dim=0, keepdim=True)
        mean_feature /= mean_feature.norm(dim=-1, keepdim=True)
    return mean_feature

def load_local_clip(model_name, model_path, device):
    print(f"[CLIP] Loading {model_name} from {model_path}")
    # Set pretrained=None to avoid downloads; weights are loaded manually below.
    model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=None, device=device)
    if model_path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state_dict = load_file(model_path)
    else:
        state_dict = torch.load(model_path, map_location="cpu")
    
    # Remove keys that may not match this model definition.
    for key in ["context_length", "input_resolution", "vocab_size"]:
        if key in state_dict: del state_dict[key]
    
    model.load_state_dict(state_dict, strict=False)
    print(f"[CLIP] Weights loaded successfully from {model_path}")
    return model.eval()

def process_scene(scene_name, clip_model, device):
    scene_dir = Path("datasets/3dovs") / scene_name
    eval_dir = scene_dir / "eval"
    eval_json_path = eval_dir / "eval_cameras.json"
    
    if not eval_json_path.exists():
        print(f"[Skip] {scene_name}: No eval_cameras.json found.")
        return

    # 1. Find the latest 3DGS training output for this scene.
    output_base = Path("outputs/3dovs/train") / scene_name
    if not output_base.exists():
        print(f"[Skip] {scene_name}: No training output found in {output_base}")
        return
    
    runs = sorted([d for d in output_base.iterdir() if d.is_dir()], key=os.path.getmtime)
    if not runs: return
    latest_run = runs[-1]
    
    iter_dir = latest_run / "point_cloud"
    max_iter = searchForMaxIteration(str(iter_dir))
    model_path = iter_dir / f"iteration_{max_iter}"
    ply_path = model_path / "point_cloud.ply"
    
    # 2. Load model parameters and structure.
    cfg_path = latest_run / "cfg_args"
    with open(cfg_path, 'r') as f:
        cfg_txt = f.read().strip()
        parsed = eval(cfg_txt, {"Namespace": argparse.Namespace})
        train_args = dotdict(vars(parsed) if hasattr(parsed, "__dict__") else parsed)
    
    gaussians = GaussianModel(**train_args.model_config['kwargs'])
    gaussians.explicit_gs = False
    gaussians.weed_ratio = 0.0
    gaussians.set_appearance(1) # Default single appearance; not always used in evaluation.
    
    gaussians.load_ply(str(ply_path))
    gaussians.load_mlp_checkpoints(str(model_path))
    gaussians.id_encoder = OneHotEncoder(gaussians.label_ids) # Ensure id_encoder exists.
    
    # 3. Load scene object metadata and vocabulary.
    obj_config_path = Path("objects") / f"{scene_name}.json"
    vocab_path = Path("objects") / f"{scene_name}_vocab.txt"
    with open(obj_config_path, 'r') as f:
        obj_config = json.load(f)
    with open(vocab_path, 'r') as f:
        vocab_labels = [line.strip() for line in f if line.strip()]
    
    # Pre-encode vocabulary text features.
    print(f"[{scene_name}] Encoding vocabulary...")
    vocab_features = []
    for label in vocab_labels:
        vocab_features.append(encode_text_ensemble(clip_model, label, device))
    vocab_features = torch.cat(vocab_features, dim=0)

    # 4. Read the original eval-camera list.
    with open(eval_json_path, 'r') as f:
        original_eval_cams = json.load(f)
    
    # Store matching full camera entries by object ID.
    filtered_eval_per_object = {oid: [] for oid in obj_config.keys()}
    
    pipe = Pipe()
    bg_white = torch.tensor([1, 1, 1], dtype=torch.float32, device="cuda")
    clip_mean = torch.tensor([0.4814, 0.4578, 0.4082], device=device).view(1, 3, 1, 1)
    clip_std = torch.tensor([0.2686, 0.2613, 0.2758], device=device).view(1, 3, 1, 1)

    print(f"[{scene_name}] Verifying {len(original_eval_cams)} views against ground truth semantics...")
    
    for jc in tqdm(original_eval_cams):
        # Create a camera object for rendering.
        # Use an "images" path so Camera's mask lookup logic remains compatible.
        img_path = str(scene_dir / "images" / f"{jc['img_name']}.png")
        # Check PNG/JPG image paths, then fall back to the eval directory.
        if not os.path.exists(img_path):
            img_path = str(scene_dir / "images" / f"{jc['img_name']}.jpg")
        if not os.path.exists(img_path):
            img_path = str(eval_dir / f"{jc['img_name']}.png")
            
        cam = Camera(
            resolution=(jc['width'], jc['height']),
            colmap_id=jc['id'],
            R=np.array(jc['R'], dtype=np.float32),
            T=np.array(jc['T'], dtype=np.float32),
            Cx=jc['width']/2.0, Cy=jc['height']/2.0,
            FoVx=jc['fovx'], FoVy=jc['fovy'],
            image=Image.new('RGB', (jc['width'], jc['height'])),
            alpha_mask=None,
            image_name=jc['img_name'],
            image_path=img_path,
            resolution_scale=1.0,
            uid=jc['id'],
            data_device=device
        )
        
        gaussians.set_anchor_mask(cam.camera_center, cam.resolution_scale)
        view_visible_mask = prefilter_voxel(cam, gaussians).squeeze()

        for oid_str, info in obj_config.items():
            oid = int(oid_str)
            source_word = info['source']
            target_mask = (gaussians.label_ids.squeeze() == oid)
            
            # Check whether the object is visible in this view.
            isolation_mask = view_visible_mask & target_mask
            if not isolation_mask.any(): continue

            # Render object-only with a white background.
            with torch.no_grad():
                pkg = render(cam, gaussians, pipe, bg_white, 
                             visible_mask=view_visible_mask, object_mask=target_mask, training=False)
                img = pkg["render"] # [3, H, W]
                
                # CLIP preprocessing.
                img_input = F.interpolate(img.unsqueeze(0), size=(224, 224), mode='bicubic', align_corners=False)
                img_input = (img_input - clip_mean) / clip_std
                img_feat = F.normalize(clip_model.encode_image(img_input), dim=-1)
                
                # Compute cosine-similarity logits and take Top-1.
                logits = (100.0 * img_feat @ vocab_features.T)
                top1_label = vocab_labels[logits.argmax().item()]

                # Keep this view if the render matches the original source semantics.
                if top1_label.lower() == source_word.lower():
                    filtered_eval_per_object[oid_str].append(jc)

    # 5. Save results under the eval directory.
    output_filename = "object_filtered_eval_cameras.json"
    out_path = eval_dir / output_filename
    with open(out_path, 'w') as f:
        json.dump(filtered_eval_per_object, f, indent=4)
    
    # Print summary statistics.
    print(f"\n[Summary] {scene_name}:")
    for oid, cams in filtered_eval_per_object.items():
        print(f"  - Object {oid} ({obj_config[oid]['source']}): {len(cams)} valid eval views")
    print(f"Final filtered config saved to: {out_path}")

def main():
    parser = argparse.ArgumentParser()
    # ViT-H-14 is recommended when the corresponding local weights are available.
    parser.add_argument("--clip_model", type=str, default="ViT-H-14")
    parser.add_argument("--clip_weights", type=str, default="models/open_clip_vit_h_14.safetensors")
    args = parser.parse_args()

    device = torch.device("cuda")
    clip_model = load_local_clip(args.clip_model, args.clip_weights, device)

    scenes = sorted([d.name for d in Path("datasets/3dovs").iterdir() if d.is_dir() and not d.name.startswith(".")])
    for scene in scenes:
        try:
            process_scene(scene, clip_model, device)
        except Exception as e:
            print(f"[Error] Failed to process scene {scene}: {e}")

if __name__ == "__main__":
    main()
