#!/usr/bin/env python3
"""
Generate and visualize novel views by perturbing camera poses.
This script shows how novel views are created for training augmentation.
"""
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


from scene import Scene, GaussianModel
from gaussian_renderer import render
from argparse import Namespace
from utils.graphics_utils import getWorld2View2, getProjectionMatrix


class dotdict(dict):
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


class Pipe:
    def __init__(self):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False


def perturb_camera_pose(camera, translation_std=0.0, rotation_std=0.0):
    """
    Create a new camera with slightly perturbed pose using COLMAP-style matrix construction.
    
    This function follows the exact same matrix construction pipeline as Camera.__init__:
    1. Modify R and T in COLMAP format
    2. Use getWorld2View2 to build world_view_transform (with trans and scale)
    3. Use getProjectionMatrix to build projection_matrix
    4. Compute full_proj_transform = world_view_transform @ projection_matrix
    
    Args:
        camera: Original camera object
        translation_std: Standard deviation for translation in world coordinates (meters)
        rotation_std: Standard deviation for rotation angle (radians)
    
    Returns:
        Perturbed camera (shallow copy with modified pose)
    """
    import copy
    
    # If both std are 0, return original camera (no perturbation)
    if translation_std == 0 and rotation_std == 0:
        return camera
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # === Step 1: Get original R and T (COLMAP format) ===
    if isinstance(camera.R, np.ndarray):
        R_orig = torch.from_numpy(camera.R).float().to(device)
        T_orig = torch.from_numpy(camera.T).float().to(device)
    else:
        R_orig = camera.R.clone().to(device)
        T_orig = camera.T.clone().to(device)
    
    # === Step 2: Compute original camera center in world coordinates ===
    # COLMAP convention: C = -R^T @ T
    cam_center_world = -R_orig.T @ T_orig

    print(f"[Original] Camera center: {cam_center_world.cpu().numpy()}")
    
    # === Step 3: Apply translation perturbation (world coordinates) ===
    if translation_std > 0:
        translation = torch.randn(3, device=device) * translation_std
        print(f"[Perturbation] Translation: {translation.cpu().numpy()}")
        cam_center_world = cam_center_world + translation
    
    # === Step 4: Apply rotation perturbation ===
    if rotation_std > 0:
        # Generate random rotation using Rodrigues formula
        rotation_axis = torch.randn(3, device=device)
        rotation_axis = rotation_axis / (rotation_axis.norm() + 1e-8)
        angle = torch.randn(1, device=device).item() * rotation_std
        print(f"[Perturbation] Rotation angle: {angle:.4f} rad ({np.degrees(angle):.2f} deg)")
        
        # Skew-symmetric matrix
        K = torch.tensor([
            [0, -rotation_axis[2], rotation_axis[1]],
            [rotation_axis[2], 0, -rotation_axis[0]],
            [-rotation_axis[1], rotation_axis[0], 0]
        ], device=device, dtype=torch.float32)
        
        # Rodrigues formula: R = I + sin(θ)K + (1-cos(θ))K²
        R_perturb = torch.eye(3, device=device) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
        R_new = R_perturb @ R_orig
    else:
        R_new = R_orig
    
    # === Step 5: Recompute T in COLMAP format ===
    # COLMAP convention: T = -R @ C
    T_new = -R_new @ cam_center_world
    
    # === Step 6: Convert back to numpy for COLMAP functions ===
    R_new_np = R_new.cpu().numpy()
    T_new_np = T_new.cpu().numpy()
    
    # === Step 7: Rebuild matrices using COLMAP's official functions ===
    # This ensures 100% consistency with Camera.__init__
    
    # Get trans and scale from original camera (default to 0 and 1 if not present)
    trans = camera.trans if hasattr(camera, 'trans') else np.array([0.0, 0.0, 0.0])
    scale = camera.scale if hasattr(camera, 'scale') else 1.0
    
    # Build world_view_transform using COLMAP's getWorld2View2
    world_view_np = getWorld2View2(R_new_np, T_new_np, trans, scale)
    world_view_transform = torch.tensor(world_view_np).transpose(0, 1).to(device)
    
    # Build projection_matrix using COLMAP's getProjectionMatrix
    projection_matrix = getProjectionMatrix(
        znear=camera.znear, 
        zfar=camera.zfar, 
        fovX=camera.FoVx, 
        fovY=camera.FoVy
    ).transpose(0, 1).to(device)
    
    # Compute full_proj_transform (same as Camera.__init__ line 94)
    full_proj_transform = (
        world_view_transform.unsqueeze(0).bmm(projection_matrix.unsqueeze(0))
    ).squeeze(0)
    
    # Compute camera center (same as Camera.__init__ line 95)
    camera_center = world_view_transform.inverse()[3, :3]
    
    # Compute c2w matrix
    c2w = world_view_transform.transpose(0, 1).inverse()
    
    # === Step 8: Create new camera with updated attributes ===
    new_camera = copy.copy(camera)
    new_camera.R = R_new_np
    new_camera.T = T_new_np
    new_camera.world_view_transform = world_view_transform
    new_camera.projection_matrix = projection_matrix
    new_camera.full_proj_transform = full_proj_transform
    new_camera.camera_center = camera_center
    new_camera.c2w = c2w
    
    return new_camera


def build_perturbed_cameras(cameras, num_perturbations, translation_std, rotation_std):
    """
    Build a list of perturbed cameras from an existing camera list.
    Returns only the perturbed cameras (no originals).
    """
    if num_perturbations <= 0:
        return []
    if translation_std == 0 and rotation_std == 0:
        return []
    perturbed_cameras = []
    for camera in cameras:
        for _ in range(num_perturbations):
            perturbed_cameras.append(
                perturb_camera_pose(
                    camera,
                    translation_std=translation_std,
                    rotation_std=rotation_std
                )
            )
    return perturbed_cameras


def generate_novel_views(args):
    """Generate and save novel views."""
    
    print("="*80)
    print("Novel View Generation")
    print("="*80)
    print(f"Model path: {args.model_path}")
    print(f"PLY file: {args.ply_file}")
    print(f"Output directory: {args.output_dir}")
    print(f"Translation std: {args.translation_std}")
    print(f"Rotation std: {args.rotation_std}")
    print(f"Number of perturbations per view: {args.num_perturbations}")
    
    if args.translation_std == 0 and args.rotation_std == 0:
        print("\n⚠️  WARNING: Both translation_std and rotation_std are 0!")
        print("   → Novel views will be IDENTICAL to original views (no perturbation)")
    
    print("="*80)
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load config
    cfg_path = os.path.join(args.model_path, "cfg_args")
    with open(cfg_path, 'r') as f:
        train_args = dotdict(vars(eval(f.read(), {"Namespace": Namespace})))
    
    if args.source_path:
        train_args.source_path = args.source_path
    
    # Load scene
    print("\n[1/3] Loading scene...")
    
    def searchForMaxIteration(folder):
        saved_iters = [int(fname.split("_")[-1]) for fname in os.listdir(folder)]
        return max(saved_iters) if saved_iters else 0
    
    scene = Scene(train_args, GaussianModel(**train_args.model_config['kwargs']), 
                  load_iteration=searchForMaxIteration(os.path.join(args.model_path, "point_cloud")), 
                  shuffle=False)
    gaussians = scene.gaussians
    
    # Load PLY if specified
    if args.ply_file:
        print(f"Loading custom PLY: {args.ply_file}")
        gaussians.load_ply(args.ply_file)
    
    print(f"✓ Scene loaded")
    
    # Setup rendering
    pipe = Pipe()
    bg_color = [1, 1, 1] if args.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device=device)
    
    # Get cameras
    cameras = scene.getTrainCameras()
    print(f"✓ Found {len(cameras)} training cameras")
    
    # Select subset if specified
    if args.num_views > 0:
        num_views = min(args.num_views, len(cameras))
        selected_indices = np.random.choice(len(cameras), num_views, replace=False)
        cameras = [cameras[i] for i in selected_indices]
        print(f"✓ Selected {num_views} cameras for perturbation")
    
    # Create output directories
    os.makedirs(args.output_dir, exist_ok=True)
    original_dir = os.path.join(args.output_dir, "original")
    novel_dir = os.path.join(args.output_dir, "novel")
    os.makedirs(original_dir, exist_ok=True)
    os.makedirs(novel_dir, exist_ok=True)
    
    print("\n[2/3] Generating novel views...")
    
    novel_view_count = 0
    
    # Debug: Test with first camera when std=0
    if args.translation_std == 0 and args.rotation_std == 0 and len(cameras) > 0:
        print("\n[DEBUG] Testing std=0 with first camera...")
        test_cam = cameras[0]
        test_perturbed = perturb_camera_pose(test_cam, 0.0, 0.0)
        
        # Check if matrices are identical
        matrices_identical = torch.allclose(
            test_cam.full_proj_transform, 
            test_perturbed.full_proj_transform,
            atol=1e-6
        )
        print(f"  ✓ Matrices identical: {matrices_identical}")
        if matrices_identical:
            print("  ✓ PASS: std=0 returns identical camera (as expected)")
        else:
            print("  ✗ FAIL: std=0 produces different camera (BUG!)")
            print(f"    Original: {test_cam.full_proj_transform}")
            print(f"    Perturbed: {test_perturbed.full_proj_transform}")
        print()
    
    with torch.no_grad():
        for cam_idx, camera in enumerate(tqdm(cameras, desc="Processing cameras")):
            # Render original view
            render_pkg = render(camera, gaussians, pipe, background)
            original_img = render_pkg["render"]
            
            # Save original
            img_np = original_img.detach().cpu().permute(1, 2, 0).numpy()
            img_np = np.clip(img_np, 0.0, 1.0)
            img_uint8 = (img_np * 255).astype(np.uint8)
            img_pil = Image.fromarray(img_uint8)
            
            original_path = os.path.join(original_dir, f"{camera.image_name}.png")
            img_pil.save(original_path)
            
            # Generate perturbed views
            for perturb_idx in range(args.num_perturbations):
                # Perturb camera
                perturbed_camera = perturb_camera_pose(
                    camera, 
                    translation_std=args.translation_std,
                    rotation_std=args.rotation_std
                )
                
                # Render novel view
                novel_pkg = render(perturbed_camera, gaussians, pipe, background)
                novel_img = novel_pkg["render"]
                
                # Save novel view
                img_np = novel_img.detach().cpu().permute(1, 2, 0).numpy()
                img_np = np.clip(img_np, 0.0, 1.0)
                img_uint8 = (img_np * 255).astype(np.uint8)
                img_pil = Image.fromarray(img_uint8)
                
                novel_path = os.path.join(novel_dir, f"{camera.image_name}_perturb{perturb_idx:02d}.png")
                img_pil.save(novel_path)
                
                novel_view_count += 1
    
    print(f"\n[3/3] Done!")
    print(f"✓ Original views: {len(cameras)} → {original_dir}")
    print(f"✓ Novel views: {novel_view_count} → {novel_dir}")
    print(f"✓ Total images: {len(cameras) + novel_view_count}")
    print("="*80)


def main():
    parser = argparse.ArgumentParser(description="Generate novel views by perturbing camera poses")
    
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to trained model")
    parser.add_argument("--ply_file", type=str, default=None,
                        help="Path to PLY file (optional, uses model's PLY if not specified)")
    parser.add_argument("--source_path", type=str, required=True,
                        help="Path to source dataset")
    parser.add_argument("--output_dir", type=str, default="novel_views_output",
                        help="Output directory for generated views")
    
    parser.add_argument("--num_views", type=int, default=10,
                        help="Number of views to perturb (0 = all views)")
    parser.add_argument("--num_perturbations", type=int, default=3,
                        help="Number of perturbations per view")
    parser.add_argument("--translation_std", type=float, default=0.0,
                        help="Standard deviation for camera translation")
    parser.add_argument("--rotation_std", type=float, default=0.0,
                        help="Standard deviation for camera rotation (radians)")
    parser.add_argument("--white_background", action="store_true",
                        help="Use white background")
    
    args = parser.parse_args()
    
    generate_novel_views(args)


if __name__ == "__main__":
    main()
