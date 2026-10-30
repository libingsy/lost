#!/usr/bin/env python3
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # repo root
_sys.path.insert(1, str(_pl.Path(__file__).resolve().parents[1] / "objectgs"))  # ObjectGS backbone
import os
import sys
import torch
import numpy as np
from PIL import Image
import argparse
from tqdm import tqdm
import json
import ast

# Add current dir to path to find modules

from scene import Scene, GaussianModel
from gaussian_renderer import render
from argparse import Namespace
from utils.graphics_utils import getWorld2View2, getProjectionMatrix
# Import the perturbation logic from the existing script
from semeval.novel_views import perturb_camera_pose

class dotdict(dict):
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

class Pipe:
    def __init__(self):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False

def generate_eval_dataset(args):
    print(f"Generating Eval Dataset")
    print(f"Source: {args.source_path}")
    
    # Infer model path if not provided
    if args.model_path is None:
        # Assuming structure: datasets/3dovs/bench -> outputs/3dovs/train/bench
        if "datasets" in args.source_path:
            parts = args.source_path.split("/")
            # Find index of "datasets"
            try:
                # Assuming path datasets/3dovs/bench
                # We need to extract '3dovs' (dataset type) and 'bench' (scene name)
                
                # Split path
                parts = args.source_path.strip("/").split("/")
                
                if "datasets" in parts:
                    idx = parts.index("datasets")
                    dataset_type = parts[idx+1] # 3dovs
                    scene_name = parts[idx+2] # bench
                
                    # Construct output base path: outputs/3dovs/train/bench
                    output_base = os.path.join("outputs", dataset_type, "train", scene_name)
                    
                    if not os.path.exists(output_base):
                         raise FileNotFoundError(f"Directory not found: {output_base}")

                    # Find all run directories (exclude hidden and ipynb_checkpoints)
                    def is_valid_run(d):
                        path = os.path.join(output_base, d)
                        return (os.path.isdir(path) and
                                not d.startswith(".") and
                                d != ".ipynb_checkpoints" and
                                os.path.exists(os.path.join(path, "cfg_args")))
                    runs = [os.path.join(output_base, d) for d in os.listdir(output_base) if is_valid_run(d)]
                    
                    if not runs:
                        raise FileNotFoundError(f"No runs found in {output_base}")
                        
                    # Sort by modification time (latest first)
                    runs.sort(key=lambda x: os.path.getmtime(x), reverse=True)
                    args.model_path = runs[0]
                    print(f"Inferred latest model path: {args.model_path}")
                else:
                     raise ValueError("Path does not contain 'datasets'")
            except Exception as e:
                # If inference fails, require explicit argument
                if args.model_path is None:
                    raise ValueError(f"Could not automatically infer model path from source '{args.source_path}'. Please provide --model_path. Error: {e}")

        else:
            raise ValueError(f"Could not infer model path from source path '{args.source_path}' (does not contain 'datasets'). Please provide --model_path explicitly.")

    print(f"Model: {args.model_path}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load config from model path
    cfg_path = os.path.join(args.model_path, "cfg_args")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Config not found at {cfg_path}")
        
    with open(cfg_path, 'r') as f:
        content = f.read().strip()
        try:
            # First try standard eval with Namespace
            cfg_dict = vars(eval(content, {"Namespace": Namespace}))
        except:
            try:
                # Fallback for ast literal eval
                cfg_dict = ast.literal_eval(content)
            except:
                # Fallback: manually parse if it's a simple Namespace string
                # This is a bit hacky but covers some edge cases
                print("Warning: Failed to parse config standard ways, attempting manual parse...")
                # Assuming format Namespace(key=val, ...)
                if content.startswith("Namespace(") and content.endswith(")"):
                    content_body = content[10:-1]
                    # This is risky, better to raise error if standard methods fail
                    raise ValueError(f"Could not parse config file: {cfg_path}")
                raise
            
    train_args = dotdict(cfg_dict)
    
    # Override source path to match the requested one
    # This ensures we load the dataset from the user-specified path
    train_args.source_path = args.source_path
    
    # Load Scene
    def searchForMaxIteration(folder):
        if not os.path.exists(folder):
            return 0
        saved_iters = [int(fname.split("_")[-1]) for fname in os.listdir(folder) if "iteration_" in fname]
        return max(saved_iters) if saved_iters else 0
    
    iteration = searchForMaxIteration(os.path.join(args.model_path, "point_cloud"))
    if iteration == 0:
        print("Warning: No trained iteration found, loading random initialization might fail if no PLY provided.")
        
    print(f"Loading trained model at iteration {iteration}")
    
    # Initialize Scene (shuffle=False to maintain order)
    scene = Scene(train_args, GaussianModel(**train_args.model_config['kwargs']), 
                  load_iteration=iteration, 
                  shuffle=False) 
                  
    gaussians = scene.gaussians
    
    # Setup rendering
    pipe = Pipe()
    # Default to white background for consistent eval visuals, or match training
    bg_color = [1, 1, 1] if args.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device=device)
    
    # Get Train Cameras Only (Scene excludes test cameras from this list automatically)
    train_cameras = scene.getTrainCameras()
    print(f"Found {len(train_cameras)} training cameras (Test cameras excluded)")
    
    # Output Directory: source_path/eval
    eval_dir = os.path.join(args.source_path, args.output_name)
    os.makedirs(eval_dir, exist_ok=True)
    print(f"Saving generated images to: {eval_dir}")
    
    # Set fixed seed for reproducibility (so train script can reconstruct same cameras)
    torch.manual_seed(42)
    np.random.seed(42)
    
    # List to store camera parameters for eval
    saved_cameras = []
    
    # Perturbation loop
    count = 0
    with torch.no_grad():
        for cam_idx, cam in enumerate(tqdm(train_cameras, desc="Generating Views")):
            # base_name usually matches the original file name without extension
            base_name = cam.image_name
            
            for i in range(args.num_perturbations):
                # Apply perturbation
                new_cam = perturb_camera_pose(
                    cam, 
                    translation_std=args.translation_std, 
                    rotation_std=args.rotation_std
                )
                
                # Render
                render_pkg = render(new_cam, gaussians, pipe, background)
                img = render_pkg["render"]
                
                # Save Image
                img_np = img.detach().cpu().permute(1, 2, 0).numpy()
                img_np = np.clip(img_np, 0.0, 1.0)
                img_uint8 = (img_np * 255).astype(np.uint8)
                img_pil = Image.fromarray(img_uint8)
                
                img_name = f"{base_name}_p{i}"
                save_path = os.path.join(eval_dir, f"{img_name}.png")
                img_pil.save(save_path)
                
                # Record Camera Parameters
                # Save essential params to reconstruct the camera later
                cam_entry = {
                    "id": count,
                    "img_name": img_name,
                    "width": new_cam.image_width,
                    "height": new_cam.image_height,
                    "fovx": float(new_cam.FoVx),
                    "fovy": float(new_cam.FoVy),
                    # R and T are numpy arrays from perturb_camera_pose
                    "R": new_cam.R.tolist(),
                    "T": new_cam.T.tolist(),
                    # Also save computed fields just in case
                    "camera_center": new_cam.camera_center.tolist(),
                }
                saved_cameras.append(cam_entry)
                
                count += 1
    
    # Save camera JSON
    json_path = os.path.join(eval_dir, "eval_cameras.json")
    with open(json_path, "w") as f:
        json.dump(saved_cameras, f, indent=4)
    print(f"Saved camera parameters to: {json_path}")
                
    print(f"Success! Generated {count} evaluation images in {eval_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate evaluation dataset with perturbed views")
    
    parser.add_argument("--source_path", type=str, required=True, 
                        help="Path to the source dataset root (e.g. datasets/3dovs/bed)")
    
    # parser.add_argument("--model_path", type=str, required=True, 
    #                     help="Path to the trained model output directory (e.g. output/bed)")
    
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to the trained model output directory. If not provided, it will be inferred from source_path (e.g. outputs/3dovs/train/bench for datasets/3dovs/bench).")

    
    parser.add_argument("--num_perturbations", type=int, default=2, 
                        help="Number of perturbed views to generate per training view (default: 2)")
    
    parser.add_argument("--translation_std", type=float, default=0.05, 
                        help="Standard deviation for camera translation perturbation (default: 0.05)")
    
    parser.add_argument("--rotation_std", type=float, default=0.05, 
                        help="Standard deviation for camera rotation perturbation in radians (default: 0.05)")
    
    parser.add_argument("--output_name", type=str, default="eval",
                        help="Name of the output subdirectory (default: eval)")
    
    parser.add_argument("--white_background", action="store_true", default=True, 
                        help="Use white background for rendering (default: True)")
    
    args = parser.parse_args()
    
    generate_eval_dataset(args)
