#!/usr/bin/env python3
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # repo root
_sys.path.insert(1, str(_pl.Path(__file__).resolve().parents[1] / "objectgs"))  # ObjectGS backbone
import os
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from tqdm import tqdm
import argparse
import json
import ast
import logging
from collections import defaultdict
from torchvision.utils import save_image

# Local imports mimicking semeval/common.py
from utils.system_utils import searchForMaxIteration
from scene import Scene, GaussianModel
from scene.cameras import Camera
from gaussian_renderer import render
from gaussian_renderer.render import prefilter_voxel
from semeval.common import dotdict, Pipe, load_local_clip, encode_text_ensemble, ImagePreprocessor, load_sam_models_for_eval

def load_json_config(path):
    if not os.path.exists(path):
        return {}
    with open(path, 'r') as f:
        return json.load(f)

def main():
    parser = argparse.ArgumentParser(description="Render objects separately and match with multiple CLIP models in eval views")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the trained model output directory")
    parser.add_argument("--input_ply", type=str, required=True, help="Path to the input PLY file (usually point_cloud.ply)")
    parser.add_argument("--vocab_path", type=str, required=True, help="Path to the vocabulary text file")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory (optional, if not set, prints to stdout)")
    parser.add_argument("--source_path", type=str, default=None, help="Source path for the scene (overrides config)")
    parser.add_argument("--eval_set", type=str, default="auto", choices=["train", "test", "all", "custom", "auto"], help="Which set of cameras to use for evaluation")
    parser.add_argument("--top_k", type=int, default=5, help="Number of top matching words to output")
    parser.add_argument("--object_config_path", type=str, default=None, help="Path to object config (objects/xxx.json) to retrieve source text")
    
    args = parser.parse_args()

    device = torch.device("cuda")
    bg_white = torch.tensor([1, 1, 1], dtype=torch.float32, device=device)
    pipe = Pipe()

    print(f"Loading config from {args.model_path}...")
    cfg_path = os.path.join(args.model_path, "cfg_args")
    if not os.path.exists(cfg_path):
        print(f"Error: cfg_args not found at {cfg_path}")
        return

    with open(cfg_path, 'r') as f:
        cfg_txt = f.read().strip()
        try:
            parsed = eval(cfg_txt, {"Namespace": argparse.Namespace})
        except NameError:
            parsed = ast.literal_eval(cfg_txt)
        train_args = dotdict(vars(parsed) if hasattr(parsed, "__dict__") else parsed)

    if args.source_path:
        train_args.source_path = args.source_path

    print("Initializing Scene...")
    scene = Scene(train_args, GaussianModel(**train_args.model_config['kwargs']), load_iteration=searchForMaxIteration(os.path.join(args.model_path, "point_cloud")), shuffle=False)
    gaussians = scene.gaussians
    gaussians.load_ply(args.input_ply)
    
    # Freeze gaussians
    for p in [gaussians._anchor, gaussians._scaling, gaussians._rotation, gaussians._offset, gaussians._anchor_feat]: 
        p.requires_grad_(False)

    # Get Cameras
    cameras = []
    
    # Try to load custom eval cameras from JSON first if source_path is provided
    custom_cameras = []
    if args.source_path:
        eval_dir = os.path.join(args.source_path, "eval")
        eval_json_path = os.path.join(eval_dir, "eval_cameras.json")
        
        if os.path.exists(eval_json_path):
            print(f"[Eval] Found eval_cameras.json at {eval_json_path}")
            with open(eval_json_path, 'r') as f:
                json_cams = json.load(f)
            
            for jc in json_cams:
                img_name = jc['img_name']
                img_path = os.path.join(eval_dir, f"{img_name}.png")
                if not os.path.exists(img_path):
                    img_path = os.path.join(eval_dir, f"{img_name}.jpg")
                
                if os.path.exists(img_path):
                    pil_img = Image.open(img_path)
                else:
                    pil_img = Image.new('RGB', (jc['width'], jc['height']), (0, 0, 0))
                
                R = np.array(jc['R'], dtype=np.float32)
                T = np.array(jc['T'], dtype=np.float32)
                
                cam = Camera(
                    resolution=(jc['width'], jc['height']),
                    colmap_id=jc['id'],
                    R=R, T=T, 
                    Cx=jc['width']/2.0, Cy=jc['height']/2.0,
                    FoVx=jc['fovx'], FoVy=jc['fovy'],
                    image=pil_img, alpha_mask=None,
                    image_name=jc['img_name'], image_path=img_path,
                    resolution_scale=1.0, uid=jc['id'],
                    data_device=device
                )
                custom_cameras.append(cam)
            print(f"[Eval] Loaded {len(custom_cameras)} cameras from eval_cameras.json")

    if args.eval_set == "custom":
        if not custom_cameras:
            print("[Error] --eval_set=custom but no eval_cameras.json found or loaded.")
            return
        cameras = custom_cameras
    elif args.eval_set == "train":
        cameras = scene.getTrainCameras()
    elif args.eval_set == "test":
        # If custom cameras exist, warn user that we are ignoring them
        if custom_cameras:
            print("[Warning] eval_cameras.json found but --eval_set=test used. Using standard test split.")
        cameras = scene.getTestCameras()
    elif args.eval_set == "all":
        cameras = scene.getTrainCameras() + scene.getTestCameras()
    elif args.eval_set == "auto":
        if custom_cameras:
            print("[Auto] Using custom eval cameras from json.")
            cameras = custom_cameras
        else:
            print("[Auto] No custom eval cameras found. Fallback to test split.")
            cameras = scene.getTestCameras()
    
    # Also check for eval_cameras.json if test cameras are empty or requested specifically?
    # For now, rely on Scene loading.
    
    print(f"Loaded {len(cameras)} cameras for evaluation.")

    # Load CLIP Models
    print("Loading CLIP models...")
    clip_models_config = {
        "RN50": "models/RN50.safetensors",
        "ViT-B-16": "models/open_clip_vit_b_16.safetensors", 
        "ViT-L-14": "models/open_clip_pytorch_model.bin",
        "ViT-H-14": "models/open_clip_vit_h_14.safetensors"
    }
    
    loaded_models = {}
    image_preprocessor = ImagePreprocessor(device)

    for name, path in clip_models_config.items():
        if os.path.exists(path):
            print(f"Loading {name} from {path}...")
            try:
                model, preprocess = load_local_clip(name, path, device)
                loaded_models[name] = {
                    "model": model,
                    "preprocess": preprocess
                }
            except Exception as e:
                print(f"Failed to load {name}: {e}")
        else:
            print(f"Skipping {name}: path {path} does not exist.")
    
    if not loaded_models:
        print("Error: No CLIP models loaded. Please check model paths.")
        return

    # Load Vocabulary
    print(f"Loading vocabulary from {args.vocab_path}...")
    with open(args.vocab_path, 'r') as f:
        vocab_labels = [line.strip() for line in f if line.strip()]
    
    # Pre-encode vocabulary features for each model
    print("Encoding vocabulary...")
    for name, m_data in loaded_models.items():
        feats = []
        for label in vocab_labels:
            feats.append(encode_text_ensemble(m_data["model"], label, device))
        m_data["vocab_features"] = torch.cat(feats, dim=0)

    # Prepare Output
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
    
    # Load Object Config for Source Text
    object_config = {}
    if args.object_config_path and os.path.exists(args.object_config_path):
        print(f"Loading object config from {args.object_config_path}...")
        object_config = load_json_config(args.object_config_path)
    
    # Identify Objects
    if gaussians.label_ids is None:
        print("Error: No label_ids found in gaussians.")
        return
        
    scene_ids = torch.unique(gaussians.label_ids).cpu().numpy().astype(int)
    # Filter out -1 if present (usually background or unlabelled)
    scene_ids = [uid for uid in scene_ids if uid >= 0]
    
    unique_ids = []
    
    # Filter IDs based on config if provided
    if object_config:
        print(f"Filtering object IDs based on config file...")
        config_ids = []
        for k in object_config.keys():
            try:
                config_ids.append(int(k))
            except ValueError:
                pass
        
        # Intersection: only process IDs that exist in BOTH scene AND config
        unique_ids = sorted(list(set(scene_ids) & set(config_ids)))
        print(f"Found {len(scene_ids)} objects in scene, {len(config_ids)} in config.")
        print(f"Processing {len(unique_ids)} objects (Intersection): {unique_ids}")
        
        skipped_ids = set(config_ids) - set(scene_ids)
        if skipped_ids:
            print(f"Warning: {len(skipped_ids)} objects in config not found in scene: {sorted(list(skipped_ids))}")
    else:
        # Fallback to all scene IDs if no config provided
        unique_ids = scene_ids
        print(f"No config provided. Processing all {len(unique_ids)} objects found in scene: {unique_ids}")

    results = {}

    for obj_id in unique_ids:
        print(f"\n{'='*40}")
        print(f"Processing Object ID: {obj_id}")
        
        # Determine Source Text
        source_text = "Unknown"
        if str(obj_id) in object_config:
            source_text = object_config[str(obj_id)].get("source", "Unknown")
        elif int(obj_id) in object_config: # Fallback for integer keys (unlikely in JSON)
            source_text = object_config[int(obj_id)].get("source", "Unknown")
            
        print(f"Source Text (Ground Truth): {source_text}")
        print(f"{'='*40}")
        
        target_mask = (gaussians.label_ids.squeeze() == obj_id)
        if not target_mask.any():
            print(f"Skipping Object ID {obj_id}: No gaussians found.")
            continue
            
        obj_results = []
        
        # Statistics for this Object
        # Structure: stats[model_name][word] = total_confidence
        stats = defaultdict(lambda: defaultdict(float))
        # Structure: source_top1_count[model_name] = count
        source_top1_count = defaultdict(int)
        view_count = 0
        
        obj_dir = None
        if args.output_dir:
            obj_dir = os.path.join(args.output_dir, f"object_{obj_id}")
            os.makedirs(obj_dir, exist_ok=True)
        
        for cam_idx, cam in enumerate(tqdm(cameras, desc=f"Rendering Obj {obj_id}")):
            # Rendering
            gaussians.set_anchor_mask(cam.camera_center, cam.resolution_scale)
            view_visible_mask = prefilter_voxel(cam, gaussians).squeeze()
            isolation_mask = view_visible_mask & target_mask
            
            # Skip views where object is not visible
            if not isolation_mask.any():
                continue
            
            view_count += 1
            render_pkg = render(cam, gaussians, pipe, bg_white, visible_mask=view_visible_mask, object_mask=target_mask, training=False)
            img_tensor = render_pkg["render"]
            
            # Save rendered image (optional, maybe first few?)
            # if obj_dir:
            #     save_image(img_tensor, os.path.join(obj_dir, f"{cam.image_name}.png"))

            view_result = {
                "view_name": cam.image_name,
                "matches": {}
            }
            
            # CLIP Matching
            # print(f"\n[View: {cam.image_name}]")
            for m_name, m_data in loaded_models.items():
                clip_model = m_data["model"]
                vocab_feats = m_data["vocab_features"]
                preprocess = m_data["preprocess"]
                
                # Preprocess image
                if preprocess is not None:
                    img_np = img_tensor.permute(1, 2, 0).detach().cpu().numpy()
                    img_np = np.clip(img_np, 0.0, 1.0)
                    img_pil = Image.fromarray((img_np * 255).astype(np.uint8))
                    img_input = preprocess(img_pil).unsqueeze(0).to(device)
                else:
                    img_input = image_preprocessor.process_for_clip(img_tensor)
                
                with torch.no_grad():
                    img_feat = F.normalize(clip_model.encode_image(img_input), dim=-1)
                    logits = (100.0 * img_feat @ vocab_feats.T)
                    probs = F.softmax(logits, dim=-1)
                    
                    values, indices = torch.topk(probs, k=args.top_k)
                    
                    # --- Statistics ---
                    # 1. Update Global Confidence Sum
                    probs_list = probs[0].cpu().numpy().tolist()
                    for idx, p in enumerate(probs_list):
                        stats[m_name][vocab_labels[idx]] += p

                    # 2. Check Top-1 Match
                    top1_idx = indices[0, 0].item()
                    top1_word = vocab_labels[top1_idx]
                    if top1_word.lower() == source_text.lower():
                        source_top1_count[m_name] += 1
                    
                    top_k_matches = []
                    # log_str = f"  {m_name}: "
                    for i in range(args.top_k):
                        idx = indices[0, i].item()
                        word = vocab_labels[idx]
                        score = values[0, i].item()
                        top_k_matches.append((word, score))
                        # log_str += f"{word}({score:.2f}) "
                    # print(log_str)
                    
                    view_result["matches"][m_name] = top_k_matches
            
            obj_results.append(view_result)
        
        # --- Summary for this Object ---
        print(f"\n{'-'*60}")
        print(f"SUMMARY FOR OBJECT ID {obj_id}")
        print(f"Source Text (Ground Truth): {source_text}")
        print(f"Total Valid Views: {view_count}")
        print(f"{'-'*60}")
        
        # Prepare Summary Data for saving
        object_summary = {
            "object_id": int(obj_id),
            "source_text": source_text,
            "total_views": view_count,
            "models": {}
        }
        
        if view_count > 0:
            for m_name in loaded_models.keys():
                # 1. Calculate Top-1 Match Percentage
                top1_match_count = source_top1_count[m_name]
                top1_ratio = (top1_match_count / view_count) * 100.0
                
                print(f"[{m_name}]")
                print(f"  Top-1 Match Ratio: {top1_ratio:.2f}% ({top1_match_count}/{view_count})")
                
                # 2. Global Top-5
                # Sort by accumulated confidence
                sorted_words = sorted(stats[m_name].items(), key=lambda x: x[1], reverse=True)
                top5 = sorted_words[:5]
                
                top5_list = []
                summary_str = "  Global Top-5 (Avg Conf): "
                for w, total_score in top5:
                    avg_score = total_score / view_count
                    summary_str += f"{w}({avg_score:.3f}) "
                    top5_list.append({"word": w, "avg_confidence": round(avg_score, 4)})
                print(summary_str)
                
                # 3. Source Rank
                source_rank = -1
                avg_src = 0.0
                # Use case-insensitive matching for source text in stats
                # stats keys are from vocab, so we need to find the key that matches source_text
                # Assuming vocab contains source_text exactly as is, or we scan
                matched_key = None
                for k in stats[m_name].keys():
                    if k.lower() == source_text.lower():
                        matched_key = k
                        break
                
                if matched_key:
                     src_score = stats[m_name][matched_key]
                     avg_src = src_score / view_count
                     # Find rank
                     for i, (w, _) in enumerate(sorted_words):
                         if w == matched_key:
                             source_rank = i + 1
                             break
                
                if source_rank != -1:
                    print(f"  -> Source '{source_text}' Rank: #{source_rank} (Avg Conf: {avg_src:.3f})")
                else:
                    print(f"  -> Source '{source_text}' not found in stats (vocab missing?)")
                print("")
                
                # Save to summary dict
                object_summary["models"][m_name] = {
                    "top1_match_ratio": round(top1_ratio, 2),
                    "top1_match_count": top1_match_count,
                    "global_top5": top5_list,
                    "source_rank": source_rank,
                    "source_avg_confidence": round(avg_src, 4)
                }
        else:
            print("No valid views found for this object.")

        results[str(obj_id)] = {
            "summary": object_summary,
            "views": obj_results
        }
        
        # Save per-object results immediately if output_dir is set
        if obj_dir:
            with open(os.path.join(obj_dir, "matches.json"), 'w') as f:
                json.dump(obj_results, f, indent=2)

    # Save summary if output_dir is set
    if args.output_dir:
        # Save detailed all_results.json
        with open(os.path.join(args.output_dir, "all_results.json"), 'w') as f:
            json.dump(results, f, indent=2)
            
        # Save compact summary only JSON
        summary_only = {k: v["summary"] for k, v in results.items()}
        with open(os.path.join(args.output_dir, "summary.json"), 'w') as f:
            json.dump(summary_only, f, indent=2)
            
        print(f"\nDone. Results saved to {args.output_dir}")
    else:
        print("\nDone.")

if __name__ == "__main__":
    main()
