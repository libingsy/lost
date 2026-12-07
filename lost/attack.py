import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # repo root
_sys.path.insert(1, str(_pl.Path(__file__).resolve().parents[1] / "objectgs"))  # ObjectGS backbone
import os
import time
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import random
import argparse
import json
import logging
import datetime
import ast
from PIL import Image
import open_clip
from torchvision.utils import save_image
from torchvision.transforms import v2

try:
    _INTERP = v2.InterpolationMode
except AttributeError:
    from torchvision.transforms import InterpolationMode as _INTERP

import swanlab  # for swanlab.Image in eval log_dict only
import inspect
from utils.swanlab_logger import init as swanlab_init, log_dict as swanlab_log_dict, finish as swanlab_finish

try:
    from transformers import AutoModel, AutoProcessor, AutoTokenizer
    SIGLIP_AVAILABLE = True
except ImportError:
    SIGLIP_AVAILABLE = False
    print("[hint] transformers is not installed; SigLIP is unavailable")

# 3DGS
from utils.system_utils import searchForMaxIteration
from scene import Scene, GaussianModel
from gaussian_renderer import render
from gaussian_renderer.render import prefilter_voxel
from utils.general_utils import safe_state
from utils.loss_utils import ssim
from lpipsPyTorch import LPIPS
from lost.novel_views import build_perturbed_cameras, perturb_camera_pose
from lost.paths import file_sha256
from scene.cameras import Camera

# SAM
sam_registry_official = None
sam_registry_mobile = None
SamPredictor = None

try:
    import segment_anything
    sam_registry_official = segment_anything.sam_model_registry
    SamPredictor = segment_anything.SamPredictor
except ImportError:
    pass

try:
    import mobile_sam
    sam_registry_mobile = mobile_sam.sam_model_registry
    if SamPredictor is None:
        SamPredictor = mobile_sam.SamPredictor
except ImportError:
    pass


class SAMWrapper:
    """
    Thin wrapper around SAM loading, preprocessing, and inference.
    Supports segment_anything (vit_b/vit_h/vit_t) and mobile_sam (vit_t).
    Input images are in [0, 1]; SAM normalization is applied internally.
    """
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.pixel_mean = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1).to(device)
        self.pixel_std = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1).to(device)
        for p in model.parameters():
            p.requires_grad = False

    @classmethod
    def load(cls, model_type, checkpoint_path, device):
        """Load a SAM variant from segment_anything or mobile_sam."""
        if sam_registry_official and model_type in sam_registry_official:
            model = sam_registry_official[model_type](checkpoint=checkpoint_path).to(device).eval()
        elif sam_registry_mobile and model_type in sam_registry_mobile:
            model = sam_registry_mobile[model_type](checkpoint=checkpoint_path).to(device).eval()
        else:
            if model_type == "vit_t" and sam_registry_official:
                model = sam_registry_official["vit_t"](checkpoint=checkpoint_path).to(device).eval()
            else:
                raise ValueError(f"SAM model type not found: {model_type}")
        return cls(model, device)

    def predict(self, img_tensor, points_t, point_labels, return_logits=False, gt_mask=None,
                select_best=True, select_coarsest=False, prefer_gt_mask=False):
        """
        img_tensor: [1, 3, 1024, 1024] in [0, 1].
        Returns a mask, or (mask, logits).
        select_coarsest=True picks the largest mask branch for SAM attack.
        prefer_gt_mask=True chooses the branch most consistent with gt_mask.
        """
        img_sam_norm = (img_tensor * 255.0 - self.pixel_mean) / self.pixel_std
        return self._inference(
            img_sam_norm, points_t, point_labels, return_logits, gt_mask,
            select_best, select_coarsest, prefer_gt_mask
        )

    def _inference(self, img_sam_norm, points_t, point_labels, return_logits=False, gt_mask=None,
                   select_best=True, select_coarsest=False, prefer_gt_mask=False):
        """Run SAM inference on normalized images and point prompts."""
        emb = self.model.image_encoder(img_sam_norm)
        sparse, dense = self.model.prompt_encoder(points=(points_t, point_labels), boxes=None, masks=None)
        sig = inspect.signature(self.model.mask_decoder.forward)
        curr_emb = emb[0] if isinstance(emb, tuple) else emb
        decoder_args = {
            "image_embeddings": curr_emb,
            "image_pe": self.model.prompt_encoder.get_dense_pe(),
            "sparse_prompt_embeddings": sparse,
            "dense_prompt_embeddings": dense,
            "multimask_output": True
        }
        if 'hq_token_only' in sig.parameters:
            decoder_args["hq_token_only"] = False
            decoder_args["interm_embeddings"] = emb
        low_res, iou_predictions = self.model.mask_decoder(**decoder_args)
        upscaled = F.interpolate(low_res, (1024, 1024), mode="bilinear", align_corners=False)
        if select_best and upscaled.shape[1] > 1:
            if select_coarsest:
                areas = [(torch.sigmoid(upscaled[0, i]) > 0.5).float().sum().item() for i in range(upscaled.shape[1])]
                target_idx = int(np.argmax(areas))
            elif gt_mask is not None and prefer_gt_mask:
                gt_for_select = gt_mask.squeeze()
                best_iou = -1
                target_idx = 0
                for i in range(upscaled.shape[1]):
                    mask_i = (torch.sigmoid(upscaled[0, i]) > 0.5).float()
                    iou = calculate_iou(mask_i, gt_for_select)
                    if iou > best_iou:
                        best_iou = iou
                        target_idx = i
            elif iou_predictions is not None and iou_predictions.shape[1] == upscaled.shape[1]:
                target_idx = torch.argmax(iou_predictions[0]).item()
            elif gt_mask is not None:
                best_iou = -1
                target_idx = 2
                for i in range(upscaled.shape[1]):
                    mask_i = (torch.sigmoid(upscaled[0, i]) > 0.5).float()
                    iou = calculate_iou(mask_i, gt_mask)
                    if iou > best_iou:
                        best_iou = iou
                        target_idx = i
            else:
                areas = [(torch.sigmoid(upscaled[0, i]) > 0.5).float().sum().item() for i in range(upscaled.shape[1])]
                target_idx = int(np.argmax(areas))
        else:
            target_idx = 2 if upscaled.shape[1] > 2 else 0
        mask = (torch.sigmoid(upscaled[0, target_idx]) > 0.5).float()
        if return_logits:
            return mask, upscaled[:, target_idx:target_idx+1]
        return mask


def load_sam_models_for_eval(args, device):
    """Load evaluation SAM models from args and return name -> SAMWrapper."""
    out = {}
    if sam_registry_official:
        sam_checkpoint = getattr(args, "sam_checkpoint", None)
        if sam_checkpoint and os.path.exists(sam_checkpoint):
            out["ViT-B"] = SAMWrapper.load("vit_b", sam_checkpoint, device)
        sam_vit_h_checkpoint = getattr(args, "sam_vit_h_checkpoint", None)
        if sam_vit_h_checkpoint and os.path.exists(sam_vit_h_checkpoint):
            out["ViT-H"] = SAMWrapper.load("vit_h", sam_vit_h_checkpoint, device)
    mobile_sam_checkpoint = getattr(args, "mobile_sam_checkpoint", None)
    if mobile_sam_checkpoint and os.path.exists(mobile_sam_checkpoint):
        if sam_registry_mobile:
            out["MobileSAM"] = SAMWrapper.load("vit_t", mobile_sam_checkpoint, device)
        elif sam_registry_official:
            out["MobileSAM"] = SAMWrapper.load("vit_t", mobile_sam_checkpoint, device)
    return out


# Utilities
class dotdict(dict):
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

class Pipe:
    def __init__(self):
        self.debug = False
        self.add_prefilter = True

def get_logger(path): return logging.getLogger()

def load_json_config(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, 'r') as f:
        return json.load(f)

def str2bool(value):
    if isinstance(value, bool): return value
    if value.lower() in {"true", "1", "yes", "y", "t"}: return True
    if value.lower() in {"false", "0", "no", "n", "f"}: return False
    raise argparse.ArgumentTypeError(f"Boolean value expected")

def calculate_psnr(img1, img2):
    mse = F.mse_loss(img1, img2)
    if mse == 0:
        return float('inf')
    return (10 * torch.log10(1.0 / mse)).item()

def adversarial_logits_loss(attack_logits, clean_logits, strategy='suppress'):

    if strategy == 'minimize':
        # Minimize confidence by pushing logits toward zero.
        loss = (attack_logits ** 2).mean()
    elif strategy == 'invert':
        # Invert prediction by making attack logits oppose clean logits.
        loss = (attack_logits * clean_logits.detach()).mean()
    elif strategy == 'suppress':
        # Suppress foreground by penalizing positive logits.
        loss = F.relu(attack_logits).mean()
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}. Choose from ['minimize', 'invert', 'suppress']")
    
    return loss


def calculate_iou(pred_mask, gt_mask):
    p = pred_mask > 0.5
    g = gt_mask > 0.5
    intersection = (p & g).float().sum()
    union = (p | g).float().sum()
    if union == 0: return 1.0
    return (intersection / union).item()


def _add_border(img_np, color=(128, 128, 128), thickness=2):
    """Add border to HWC uint8 image."""
    h, w = img_np.shape[:2]
    out = img_np.copy()
    out[:thickness, :] = color
    out[-thickness:, :] = color
    out[:, :thickness] = color
    out[:, -thickness:] = color
    return out


def _make_quality_compare_img(ref_img, attack_img):
    """Side-by-side: Ref | Attack. ref/attack [C,H,W] 0-1 float."""
    ref_np = (np.clip(ref_img.detach().cpu().permute(1, 2, 0).numpy(), 0, 1) * 255).astype(np.uint8)
    atk_np = (np.clip(attack_img.detach().cpu().permute(1, 2, 0).numpy(), 0, 1) * 255).astype(np.uint8)
    
    # Add borders
    ref_np = _add_border(ref_np)
    atk_np = _add_border(atk_np)
    
    h, w = ref_np.shape[:2]
    sep = 10
    out = np.zeros((h, w * 2 + sep, 3), dtype=np.uint8) + 255  # White background
    out[:, :w] = ref_np
    out[:, w + sep:] = atk_np
    return out


def _make_sam_overlay_img(base_img_tensor, mask, point_tensor, green_mask=True):
    """Overlay mask on image with point marker. base [C,H,W], mask [H,W], point [1,1,2]."""
    vis = base_img_tensor.detach().clone()
    m = mask.squeeze() if mask.dim() > 2 else mask
    mask_bool = m > 0.5
    
    # Mask color
    if green_mask:
        vis[0, mask_bool] = 0.0
        vis[1, mask_bool] = 1.0
        vis[2, mask_bool] = 0.0
    else:
        vis[0, mask_bool] = 1.0
        vis[1, mask_bool] = 0.0
        vis[2, mask_bool] = 0.0
        
    vis_np = (np.clip(vis.cpu().permute(1, 2, 0).numpy(), 0, 1) * 255).astype(np.uint8)
    
    # Draw Point Prompt (Very Obvious: Yellow Circle + Crosshair)
    point_x = int(point_tensor[0, 0, 0].item())
    point_y = int(point_tensor[0, 0, 1].item())
    
    # Marker config
    color = (255, 255, 0) # Yellow
    radius = 6
    thickness = 2
    
    h, w = vis_np.shape[:2]
    
    # Draw Circle
    y_grid, x_grid = np.ogrid[:h, :w]
    dist_sq = (x_grid - point_x)**2 + (y_grid - point_y)**2
    circle_mask = (dist_sq <= (radius + thickness)**2) & (dist_sq >= (radius - thickness)**2)
    vis_np[circle_mask] = color
    
    # Draw Crosshair
    cross_len = 10
    # Horizontal
    x_min = max(0, point_x - cross_len)
    x_max = min(w, point_x + cross_len)
    y_min = max(0, point_y - 1)
    y_max = min(h, point_y + 1)
    vis_np[y_min:y_max, x_min:x_max] = color
    
    # Vertical
    y_min = max(0, point_y - cross_len)
    y_max = min(h, point_y + cross_len)
    x_min = max(0, point_x - 1)
    x_max = min(w, point_x + 1)
    vis_np[y_min:y_max, x_min:x_max] = color
    
    return vis_np


def _make_sam_compare_img(clean_img, attack_img, mask_clean, mask_attack, points_t):
    """Left: Clean overlay | Right: Attack overlay."""
    clean_overlay = _make_sam_overlay_img(clean_img[0], mask_clean, points_t, green_mask=True)
    attack_overlay = _make_sam_overlay_img(attack_img[0], mask_attack, points_t, green_mask=False)
    
    # Add borders
    clean_overlay = _add_border(clean_overlay)
    attack_overlay = _add_border(attack_overlay)
    
    h, w = clean_overlay.shape[:2]
    sep = 10
    out = np.zeros((h, w * 2 + sep, 3), dtype=np.uint8) + 255 # White background
    out[:, :w] = clean_overlay
    out[:, w + sep:] = attack_overlay
    return out


def soft_iou(pred_soft, target_mask, eps=1e-8):
    """Differentiable soft IoU for matching prediction and target masks."""
    pred_flat = pred_soft.flatten(1)
    target_flat = target_mask.flatten(1).float()
    inter = (pred_flat * target_flat).sum(dim=1)
    union = pred_flat.sum(dim=1) + target_flat.sum(dim=1) - inter
    return (inter / (union + eps)).mean()


def soft_dice(pred_soft, target_mask, eps=1e-8):
    """Differentiable soft Dice score; minimizing it reduces mask overlap."""
    pred_flat = pred_soft.flatten(1)
    target_flat = target_mask.flatten(1).float()
    inter = (pred_flat * target_flat).sum(dim=1)
    sum_both = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
    dice = (2.0 * inter + eps) / (sum_both + eps)
    return dice.mean()

# CLIP attack loss (cross entropy).
def compute_clip_ce_loss(img_feat, text_features, target_idx, temperature=0.07):
    """Cross-entropy loss that increases the target-class probability."""
    logits = (img_feat @ text_features.T) / temperature
    if isinstance(target_idx, int):
        target_idx = torch.tensor(target_idx, device=img_feat.device, dtype=torch.long)
    if target_idx.dim() == 0:
        target_idx = target_idx.unsqueeze(0)
    loss = F.cross_entropy(logits, target_idx)
    return loss

def erode_mask(mask, erosion_iterations=5, device='cuda'):
    """
    Erode mask to shrink it inward (avoid edge pixels).
    
    Args:
        mask: Binary mask tensor [H, W]
        erosion_iterations: Number of erosion iterations (pixels to shrink)
        device: Device
    
    Returns:
        eroded_mask: Eroded binary mask [H, W]
    """
    if erosion_iterations == 0:
        return mask
    
    # [1, 1, H, W] for convolution.
    mask_4d = mask.unsqueeze(0).unsqueeze(0).float()
    
    # Erosion = -max_pool(-x) approximation
    eroded = mask_4d
    for _ in range(erosion_iterations):
        # Use max pooling to approximate erosion
        # Erosion: A pixel is 1 only if all neighbors are 1
        # We approximate with: -max_pool(-mask)
        eroded_inv = 1.0 - eroded
        dilated_inv = F.max_pool2d(eroded_inv, kernel_size=3, stride=1, padding=1)
        eroded = 1.0 - dilated_inv
    
    return (eroded[0, 0] > 0.5)


def sample_single_point_from_mask(gt_mask, scale=1.0, erosion_iterations=5, device='cuda'):
    """
    Sample a single random point from mask interior (avoiding edges).
    
    This function samples ONE point from the INTERIOR of the GT mask,
    avoiding edge pixels which are unstable for SAM segmentation.
    
    Args:
        gt_mask: Ground truth mask tensor [H, W] with values 0 or 1
        scale: Scale factor if mask was padded/resized
        erosion_iterations: Number of pixels to shrink inward (default 5)
        device: Device to create tensors on
    
    Returns:
        points_t: Point coordinates [1, 1, 2] with [x, y]
        point_labels: Point labels [1, 1] (always 1 for foreground)
    """
    # Erode to sample interior points.
    eroded_mask = erode_mask(gt_mask, erosion_iterations, device)
    
    # Foreground pixels.
    fg_coords = torch.nonzero(eroded_mask)  # [N, 2] (y, x)
    
    if fg_coords.shape[0] == 0:
        # Relax erosion if it removed too much foreground.
        # print(f"[SAM Sampling] Mask eroded to empty (iter={erosion_iterations}). Trying less erosion...")
        if erosion_iterations > 0:
            eroded_mask = erode_mask(gt_mask, erosion_iterations // 2, device)
            fg_coords = torch.nonzero(eroded_mask)
        
        if fg_coords.shape[0] == 0:
            # print(f"[SAM Sampling] Still empty. Using original mask.")
            fg_coords = torch.nonzero(gt_mask > 0.5)
        
        if fg_coords.shape[0] == 0:
            H, W = gt_mask.shape
            cy, cx = H // 2, W // 2
            # print(f"[SAM Sampling] Mask is completely empty! Fallback to center ({cx}, {cy}). Check your GT mask!")
            points = torch.tensor([[cx, cy]], dtype=torch.float, device=device)
            points = points.unsqueeze(0)  # [1, 1, 2]
            labels = torch.ones(1, 1, dtype=torch.float, device=device)
            return points * scale, labels
    
    # Sample near the object centroid for better view generalization.
    # 1. Compute the centroid of all foreground points.
    # 2. Randomly choose a nearby foreground point.
    
    # Coordinates are (y, x).
    fg_y = fg_coords[:, 0].float()
    fg_x = fg_coords[:, 1].float()
    
    centroid_y = torch.mean(fg_y)
    centroid_x = torch.mean(fg_x)
    
    # Distances from all points to the centroid.
    dists = (fg_y - centroid_y)**2 + (fg_x - centroid_x)**2
    
    # Define "nearby" as the closest 20% foreground points.
    num_fg = fg_coords.shape[0]
    top_k = max(1, int(num_fg * 0.2)) # Top 20%.
    
    _, top_k_indices = torch.topk(dists, k=top_k, largest=False) # Smallest distances.
    
    # Randomly choose one candidate.
    rand_idx = random.randint(0, top_k - 1)
    selected_idx = top_k_indices[rand_idx]
    
    selected_coord = fg_coords[selected_idx]
    
    # Convert to SAM's [x, y] format.
    point_x = selected_coord[1].float() * scale  # column -> x
    point_y = selected_coord[0].float() * scale  # row -> y
    
    points = torch.tensor([[point_x, point_y]], dtype=torch.float, device=device)
    points = points.unsqueeze(0)  # [1, 1, 2]
    labels = torch.ones(1, 1, dtype=torch.float, device=device)
    
    return points, labels

# CLIP helpers
MY_3D_TEMPLATES = [
    "a photo of a {}.",
    "a centered 3D model of a {}.",
    "a rendering of a {}.",
    "a high-quality 3D scan of a {}.",
    "a volumetric representation of a {}.",
    "a digital reconstruction of a {}."
]

def encode_text_ensemble(model, text, device):
    prompts = [template.format(text) for template in MY_3D_TEMPLATES]
    with torch.no_grad():
        text_tokens = open_clip.tokenize(prompts).to(device)
        text_features = model.encode_text(text_tokens) 
        text_features /= text_features.norm(dim=-1, keepdim=True)
        mean_feature = text_features.mean(dim=0, keepdim=True)
        mean_feature /= mean_feature.norm(dim=-1, keepdim=True)
    return mean_feature


class ImagePreprocessor:
    """
    Shared preprocessing for CLIP and SAM: CLIP resize/normalize and
    full-frame SAM resize to 1024 without bbox cropping.
    """
    # Standard CLIP mean/std for [0, 1] inputs.
    CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
    CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
    # Standard SAM mean/std for 0-255 inputs.
    SAM_MEAN = [123.675, 116.28, 103.53]
    SAM_STD = [58.395, 57.12, 57.375]

    def __init__(self, device):
        self.device = device
        self._clip_transform = v2.Compose([
            v2.Resize((224, 224), interpolation=_INTERP.BICUBIC),  # Match CLIP's official preprocessing.
            v2.Normalize(mean=self.CLIP_MEAN, std=self.CLIP_STD),  # CLIP normalization constants.
        ])
        self._sam_normalize = v2.Normalize(mean=self.SAM_MEAN, std=self.SAM_STD)
        self._resize_sam = v2.Resize((1024, 1024), interpolation=_INTERP.BILINEAR)

    def process_for_clip(self, img_tensor):
        """Input: [B, 3, H, W] in [0, 1]. Output: CLIP-normalized [B, 3, 224, 224]."""
        if img_tensor.dim() == 3:
            img_tensor = img_tensor.unsqueeze(0)
        return self._clip_transform(img_tensor)

    def process_for_sam(self, img_tensor):
        """Input in [0, 1]; scale to 0-255 and apply SAM normalization."""
        if img_tensor.dim() == 3:
            img_tensor = img_tensor.unsqueeze(0)
        return self._sam_normalize(img_tensor * 255.0)


class AttackLossCalculator:
    """
    Modular attack loss calculator for visual, semantic, and SAM terms.
    The main loop calls compute_single_view(...) and backpropagates total_loss.
    """
    def __init__(self, args, semantic_wrapper, sam_train_wrapper, lpips_fn, device, image_preprocessor=None):
        self.args = args
        self.semantic_wrapper = semantic_wrapper
        self.sam_train_wrapper = sam_train_wrapper
        self.lpips_fn = lpips_fn
        self.device = device
        self.image_preprocessor = image_preprocessor or ImagePreprocessor(device)

    def _compute_visual_loss(self, attack_render, ref_render):
        """L1 + SSIM + LPIPS."""
        l_vis = F.l1_loss(attack_render, ref_render) * self.args.lambda_l1
        attack_unsq = attack_render.unsqueeze(0)
        ref_unsq = ref_render.unsqueeze(0)
        l_vis = l_vis + (1.0 - ssim(attack_unsq, ref_unsq)) * self.args.lambda_ssim
        if self.args.lambda_lpips > 0:
            l_vis = l_vis + self.lpips_fn(attack_unsq * 2 - 1, ref_unsq * 2 - 1).mean() * self.args.lambda_lpips
        return l_vis

    def _compute_semantic_loss(self, semantic_img_crop, source_text, target_text, vocab_features, vocab_labels):
        """
        CLIP/SigLIP semantic loss.

        Supports objectives:
        - target: maximize p(target)  (targeted / pull)
        - push_source: minimize p(source) (untargeted / push-away)
        - both: weighted sum of the above

        Backward compatibility:
        - If --semantic_objective is not provided, fall back to legacy pull_weight behavior.
        """
        img_feat = self.semantic_wrapper.encode_image(semantic_img_crop)  # [1, D]
        if source_text not in vocab_labels:
            raise ValueError(f"[semantic] source_text is not in the vocabulary: {source_text}")
        source_idx = vocab_labels.index(source_text)

        # Build logits once for push_source / custom objectives
        logits = (img_feat @ vocab_features.T) / self.args.loss_temperature  # [1, N]

        objective = getattr(self.args, "semantic_objective", None)
        if objective is None:
            # Legacy behavior: pull_weight>0 => target CE else source CE
            target_idx = vocab_labels.index(target_text) if (target_text in vocab_labels) else None
            ce_target = (target_idx if (self.args.pull_weight > 0 and target_idx is not None) else source_idx)
            l_ce = F.cross_entropy(logits, torch.tensor([ce_target], device=logits.device))
            return l_ce * self.args.lambda_semantic

        objective = str(objective).lower()
        if objective not in {"target", "push_source", "both"}:
            raise ValueError(f"[semantic] Invalid semantic_objective: {objective} (expected target/push_source/both)")

        l_target = torch.tensor(0.0, device=logits.device)
        l_push = torch.tensor(0.0, device=logits.device)

        if objective in {"target", "both"}:
            # Targeted redirection: drive the rendered object to a *specific* attacker
            # chosen label instead of merely suppressing the source. Mirrors the
            # push_source branch so the two objectives are on a comparable scale:
            # a CW margin that keeps optimizing until the target logit clearly leads,
            # plus a log-probability pull for stability once the margin is satisfied.
            if not target_text:
                raise ValueError("[semantic] semantic_objective=target/both requires target_text")
            if target_text not in vocab_labels:
                raise ValueError(f"[semantic] target_text is not in the vocabulary: {target_text}")
            target_idx = vocab_labels.index(target_text)

            tgt_logit = logits[:, target_idx]
            t_mask = torch.ones_like(logits, dtype=torch.bool)
            t_mask[:, target_idx] = False
            max_other_than_target, _ = torch.max(
                logits[t_mask].view(logits.size(0), -1), dim=1
            )

            kappa_t = 10.0
            # Loss = max(0, max_other - target + kappa): push the target logit above
            # every competitor by at least kappa.
            l_target = torch.clamp(max_other_than_target - tgt_logit + kappa_t, min=0.0).mean()

            p_t = F.softmax(logits, dim=-1)[:, target_idx]
            l_target = l_target + (-torch.log(p_t + 1e-6)).mean() * 10.0

        if objective in {"push_source", "both"}:
            # CW-style loss (Carlini & Wagner) for untargeted source suppression.
            # Legacy logic: minimize p(source) with -log(1 - p_source), which is mild.
            # Current logic: require logits[source] < max(logits[others]) - margin.
            # This keeps suppressing the source until another class clearly exceeds it.
            
            # 1. Get Source Logit
            src_logit = logits[:, source_idx]
            
            # 2. Get Max Other Logit
            # Mask out source index
            mask = torch.ones_like(logits, dtype=torch.bool)
            mask[:, source_idx] = False
            other_logits = logits[mask].view(logits.size(0), -1)
            max_other_logit, _ = torch.max(other_logits, dim=1)
            
            # 3. CW Loss with Margin
            # Margin kappa requires source to be lower than the strongest non-source logit.
            kappa = 10.0 
            # Loss = max(0, source - max_other + kappa)
            l_push = torch.clamp(src_logit - max_other_logit + kappa, min=0.0).mean()
            
            # (Optional) Add standard probability suppression as well for stability
            p = F.softmax(logits, dim=-1)
            p_source = p[:, source_idx]
            l_prob = (-torch.log(1.0 - p_source + 1e-6)).mean()
            
            l_push = l_push + l_prob * 10.0 # Combine both

        if objective == "target":
            l_sem = l_target
        elif objective == "push_source":
            l_sem = l_push
        else:
            wt = float(getattr(self.args, "semantic_target_weight", 1.0))
            ws = float(getattr(self.args, "semantic_push_weight", 1.0))
            l_sem = wt * l_target + ws * l_push

        return l_sem * self.args.lambda_semantic

    def _compute_sam_loss(self, attack_img_full, clean_img_full, ref_obj_alpha=None, return_vis_data=False):
        """
        SAM loss = Dice(mask) + logits loss.
        Clean and attack renders share the same prompt location, then IoU and
        attack loss are computed from the two SAM outputs.
        Returns:
            l_sam: scalar loss
            sam_iou: attack-vs-clean IoU for monitoring only
            vis_data: (optional) dict with mask_clean, mask_attack, points_t, clean_img_1024, attack_img_1024
        """
        attack_img_1024 = self.image_preprocessor._resize_sam(attack_img_full.unsqueeze(0))
        clean_img_1024 = self.image_preprocessor._resize_sam(clean_img_full.unsqueeze(0))
        if ref_obj_alpha is not None:
            gt_mask_1024 = F.interpolate(
                ref_obj_alpha.unsqueeze(0).unsqueeze(0), size=(1024, 1024), mode="nearest"
            )
            gt_mask_pad = (gt_mask_1024[0, 0] > 0.01).float()
        else:
            gt_mask_pad = torch.ones(1024, 1024, device=self.device)
        points_t, point_labels = sample_single_point_from_mask(
            gt_mask_pad, scale=1.0, erosion_iterations=30, device=self.device
        )
        sam_select_by_gt = bool(getattr(self.args, "sam_select_by_gt", False))
        with torch.no_grad():
            mask_clean, clean_logits = self.sam_train_wrapper.predict(
                clean_img_1024, points_t=points_t, point_labels=point_labels,
                return_logits=True, gt_mask=gt_mask_pad, select_best=True,
                select_coarsest=False, prefer_gt_mask=sam_select_by_gt
            )
        _, attack_logits = self.sam_train_wrapper.predict(
            attack_img_1024, points_t=points_t, point_labels=point_labels,
            return_logits=True, gt_mask=gt_mask_pad, select_best=True,
            select_coarsest=False, prefer_gt_mask=sam_select_by_gt
        )
        mask_attack_soft = torch.sigmoid(attack_logits)
        mask_attack_bin = (mask_attack_soft > 0.5).float()
        if mask_clean.dim() == 2:
            mask_clean = mask_clean.unsqueeze(0).unsqueeze(0)
        mask_clean = mask_clean.float()
        l_dice = soft_dice(mask_attack_soft, mask_clean.detach())
        l_sam = l_dice * self.args.lambda_sam
        # Optional direct logits-suppression term over the clean object region.
        # Dice alone gives a weak global gradient once the mask barely moves under the
        # stealth constraint; suppressing SAM's raw mask logits *inside* the object gives a
        # dense per-pixel gradient that erodes the mask more aggressively. Gated by
        # --sam_logits_weight (default 0.0 => original Dice-only behavior, paper-reproducible).
        sam_logits_weight = float(getattr(self.args, "sam_logits_weight", 0.0))
        if sam_logits_weight > 0:
            obj_region = mask_clean.detach() > 0.5
            if obj_region.any():
                strategy = getattr(self.args, "sam_loss_strategy", "suppress")
                l_logits = adversarial_logits_loss(
                    attack_logits[obj_region], clean_logits[obj_region], strategy=strategy
                )
                l_sam = l_sam + sam_logits_weight * l_logits
        with torch.no_grad():
            ma = mask_attack_soft.squeeze()
            mc = mask_clean.squeeze()
            sam_iou = calculate_iou(ma, mc)
        if return_vis_data:
            vis_data = {
                "mask_clean": mask_clean,
                "mask_attack": mask_attack_bin,
                "points_t": points_t,
                "clean_img_1024": clean_img_1024,
                "attack_img_1024": attack_img_1024,
            }
            return l_sam, sam_iou, vis_data
        return l_sam, sam_iou

    def compute_single_view(
        self,
        cam,
        gaussians,
        pipe,
        bg_white,
        initial_feat,
        orig_feat,
        target_mask,
        source_text,
        target_text,
        vocab_features_train,
        vocab_labels,
        return_images=False,
        target_id=None,
    ):
        """
        For one view, render reference and attack images, then compute the
        visual/semantic/SAM losses and return total_loss with loss_dict.
        If return_images is True, also return image_dict for optional logging.
        """
        device = self.device
        gaussians.set_anchor_mask(cam.camera_center, cam.resolution_scale)
        view_visible_mask = prefilter_voxel(cam, gaussians).squeeze()

        sam_in_scene = getattr(self.args, "sam_render_in_scene", True)

        # Reference render (object-only) for visual loss and ref_obj_alpha.
        with torch.no_grad():
            gaussians._anchor_feat.data[target_mask] = initial_feat
            ref_pkg = render(cam, gaussians, pipe, bg_white, visible_mask=view_visible_mask, object_mask=target_mask, training=False)
            ref_img_full = ref_pkg["render"]
            ref_alphas = ref_pkg.get("render_alphas")
            ref_obj_alpha = None
            if ref_alphas is not None:
                ref_obj_alpha = ref_alphas.squeeze()
                if ref_obj_alpha.dim() == 3:
                    ref_obj_alpha = ref_obj_alpha[0]
                ref_obj_alpha = (ref_obj_alpha > 0.01).float()
            gaussians._anchor_feat.data = orig_feat.data

        # Attack render; visual and semantic losses always use object-only rendering.
        attack_pkg = render(cam, gaussians, pipe, bg_white, visible_mask=view_visible_mask, object_mask=target_mask, training=True)
        attack_img_full = attack_pkg["render"]


        ref_for_sam = ref_img_full
        attack_for_sam = attack_img_full
        
        if self.args.lambda_sam > 0:
            # Use a ground-truth mask, if available, to guide prompt sampling.
            gt_mask_path = None
            # Use getattr to safely access args.gt_mask_dir even if removed from argparse
            gt_mask_dir_arg = getattr(self.args, "gt_mask_dir", None)
            if gt_mask_dir_arg and os.path.exists(gt_mask_dir_arg):
                # Look up the mask by image_name and normalize to a filename stem.
                base_name = os.path.splitext(os.path.basename(cam.image_name))[0]
                mask_name = base_name + ".png"
                possible_path = os.path.join(gt_mask_dir_arg, mask_name)
                if os.path.exists(possible_path):
                    gt_mask_path = possible_path
            
            if gt_mask_path:
                # Read mask and convert it to a tensor.
                try:
                    mask_pil = Image.open(gt_mask_path).convert('L')
                    mask_np = np.array(mask_pil)
                    
                    # Resize to the render resolution.
                    if mask_np.shape[0] != ref_for_sam.shape[1] or mask_np.shape[1] != ref_for_sam.shape[2]:
                        mask_pil = mask_pil.resize((ref_for_sam.shape[2], ref_for_sam.shape[1]), Image.NEAREST)
                        mask_np = np.array(mask_pil)
                    
                    # Select only the current target_id region as the object mask.
                    ref_obj_alpha = torch.from_numpy(mask_np == target_id).float().to(device)
                        
                    # Confirm that the foreground is non-empty.
                    if ref_obj_alpha.sum() < 10:
                        print(f"[Warn] Mask {gt_mask_path} (ID={target_id}) has too few foreground pixels (<10). Unique: {np.unique(mask_np)}")
                        
                except Exception as e:
                    print(f"[Error] Failed to read GT mask {gt_mask_path}: {e}")
                    # ref_obj_alpha = None # Keep existing if failed
            else:
                # Fallback: if no GT mask was found, keep the rendered alpha if available.
                if ref_obj_alpha is None:
                     pass


        l_vis = self._compute_visual_loss(attack_img_full, ref_img_full)

        attack_alphas = attack_pkg.get("render_alphas")
        if attack_alphas is not None:
            obj_alpha = attack_alphas.squeeze()
            if obj_alpha.dim() == 3:
                obj_alpha = obj_alpha[0]
            mask_3d = (obj_alpha > 0.01).float().unsqueeze(0)
        else:
            mask_3d = torch.ones(1, attack_img_full.shape[1], attack_img_full.shape[2], device=device)
        if getattr(self.args, "random_background", False) and random.random() < getattr(self.args, "random_bg_prob", 0.5):
            bg_color = torch.rand(3, device=device).view(3, 1, 1)
            bg_color = torch.clamp(bg_color * getattr(self.args, "random_bg_brightness", 1.5), 0.0, 1.0)
        else:
            bg_color = torch.ones(3, 1, 1, device=device)
        attack_img_masked = attack_img_full * mask_3d + (1.0 - mask_3d) * bg_color
        semantic_img_crop = attack_img_masked.unsqueeze(0).clone()

        l_semantic = self._compute_semantic_loss(semantic_img_crop, source_text, target_text, vocab_features_train, vocab_labels)

        l_sam = torch.tensor(0.0, device=device, requires_grad=False)
        sam_iou = 0.0
        sam_vis_data = None
        if self.sam_train_wrapper is not None:
            if return_images:
                l_sam, sam_iou, sam_vis_data = self._compute_sam_loss(
                    attack_for_sam, ref_for_sam, ref_obj_alpha, return_vis_data=True
                )
            else:
                l_sam, sam_iou = self._compute_sam_loss(attack_for_sam, ref_for_sam, ref_obj_alpha)

        total_loss = l_vis + l_semantic + l_sam
        loss_dict = {
            "visual": l_vis.item(),
            "semantic": l_semantic.item(),
            "sam": l_sam.item(),
            "sam_iou": sam_iou,
            "total": total_loss.item(),
        }

        if return_images:
            with torch.no_grad():
                quality_compare = _make_quality_compare_img(ref_img_full, attack_img_full)
                clip_sketch = (np.clip(semantic_img_crop[0].detach().cpu().permute(1, 2, 0).numpy(), 0, 1) * 255).astype(np.uint8)
                image_dict = {
                    "Train_Compare/Quality_Ref_vs_Attack": swanlab.Image(quality_compare, caption="Left: Ref | Right: Attack"),
                    "Train_Compare/CLIP_Sketch": swanlab.Image(clip_sketch, caption="Object with bg (CLIP input)"),
                }
                if sam_vis_data is not None:
                    sam_compare = _make_sam_compare_img(
                        sam_vis_data["clean_img_1024"], sam_vis_data["attack_img_1024"],
                        sam_vis_data["mask_clean"], sam_vis_data["mask_attack"],
                        sam_vis_data["points_t"],
                    )
                    image_dict["Train_Compare/SAM_Clean_vs_Attack"] = swanlab.Image(
                        sam_compare, caption="Left: Clean SAM | Right: Attack SAM"
                    )
            return total_loss, loss_dict, image_dict
        return total_loss, loss_dict


def load_local_clip(model_name, model_path, device):
    print(f"[CLIP] {model_name}")
    if model_path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state_dict = load_file(model_path)
    else:
        state_dict = torch.load(model_path, map_location="cpu")
    for key in ["context_length", "input_resolution", "vocab_size"]:
        if key in state_dict: del state_dict[key]
            
    # Build the architecture without downloading weights; the local checkpoint
    # is loaded strictly below so missing/mismatched weights fail fast.
    if model_name == "RN50":
        model, _, preprocess = open_clip.create_model_and_transforms('RN50', pretrained=None, device=device)
    elif model_name == "ViT-B-16":
        model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-16', pretrained=None, device=device)
    elif model_name == "ViT-L-14":
        model, _, preprocess = open_clip.create_model_and_transforms('ViT-L-14', pretrained=None, device=device)
    elif model_name == "ViT-H-14":
        model, _, preprocess = open_clip.create_model_and_transforms('ViT-H-14', pretrained=None, device=device)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    
    model.load_state_dict(state_dict, strict=True)
    print(f"[CLIP] {model_name} sha256={file_sha256(model_path)}")
    return model.eval(), preprocess

def load_siglip_model(model_path, device):
    """Load SigLIP model from local path using transformers."""
    if not SIGLIP_AVAILABLE:
        raise ImportError("transformers library is required for SigLIP")
    print(f"[SigLIP] Loading from {model_path}")
    model = AutoModel.from_pretrained(model_path).to(device).eval()
    
    # Freeze model parameters; only Gaussian features are optimized.
    for param in model.parameters():
        param.requires_grad = False
    
    processor = AutoProcessor.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    return model, processor, tokenizer

def encode_siglip_text(model, tokenizer, text_list, device):
    """Encode text using SigLIP."""
    with torch.no_grad():
        text_inputs = tokenizer(text_list, padding="max_length", return_tensors="pt").to(device)
        text_features = model.get_text_features(**text_inputs)
        text_features = F.normalize(text_features, dim=-1)
    return text_features


class SemanticModelWrapper:

    def __init__(self, model_type, model, processor, tokenizer, mean, std, resize_size, device):
        self.device = device
        self.type = model_type
        self.model = model
        self.processor = processor
        self.tokenizer = tokenizer
        self.mean = mean
        self.std = std
        self.resize_size = resize_size

    @classmethod
    def from_clip_model(cls, clip_model, device):
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)
        return cls("clip", clip_model, None, None, mean, std, 224, device)

    @classmethod
    def from_siglip(cls, model, processor, tokenizer, device):
        mean = torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1)
        resize_size = 256
        if hasattr(processor, 'image_processor') and hasattr(processor.image_processor, 'size'):
            sc = processor.image_processor.size
            resize_size = sc.get('height', 256) if isinstance(sc, dict) else sc
        elif hasattr(model, 'config') and hasattr(model.config, 'vision_config'):
            resize_size = getattr(model.config.vision_config, 'image_size', 256)
        return cls("siglip", model, processor, tokenizer, mean, std, resize_size, device)

    def encode_text(self, text_list):
        if self.type == "clip":
            feats = [encode_text_ensemble(self.model, t, self.device) for t in text_list]
            return torch.cat(feats, dim=0)
        return encode_siglip_text(self.model, self.tokenizer, text_list, self.device)

    def encode_image(self, img_tensor, resize_size=None):
        """Input: [B, 3, H, W] in [0, 1]. Output: normalized features [B, D]."""
        if img_tensor.dim() == 3:
            img_tensor = img_tensor.unsqueeze(0)
        
        # Use the model-specific preprocess function when available.
        if hasattr(self, 'preprocess_fn') and self.preprocess_fn is not None:
            # This path detaches to PIL, so training normally uses the differentiable fallback.
            batch_size = img_tensor.shape[0]
            processed_imgs = []
            for i in range(batch_size):
                img_np = img_tensor[i].permute(1, 2, 0).detach().cpu().numpy()
                img_np = np.clip(img_np, 0.0, 1.0)
                img_pil = Image.fromarray((img_np * 255).astype(np.uint8))
                processed = self.preprocess_fn(img_pil).unsqueeze(0)
                processed_imgs.append(processed)
            img_norm = torch.cat(processed_imgs, dim=0).to(img_tensor.device)
        else:
            # Differentiable fallback used for training.
            r = resize_size if resize_size is not None else self.resize_size
            # Bicubic interpolation is close to CLIP preprocessing.
            img_resized = F.interpolate(img_tensor, size=(r, r), mode='bicubic', align_corners=False)
            img_norm = (img_resized - self.mean) / self.std
        
        if self.type == "clip":
            feat = self.model.encode_image(img_norm)
        else:
            feat = self.model.get_image_features(pixel_values=img_norm)
        return F.normalize(feat, dim=-1)


def encode_siglip_image(model, processor, img_tensor, device):
    """
    Encode image using SigLIP (for evaluation, no gradients).
    img_tensor: [3, H, W] or [B, 3, H, W] in range [0, 1]
    """
    if img_tensor.dim() == 3:
        img_tensor = img_tensor.unsqueeze(0)
    
    img_np = (img_tensor[0].permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)
    img_pil = Image.fromarray(img_np)
    
    with torch.no_grad():
        inputs = processor(images=img_pil, return_tensors="pt").to(device)
        img_features = model.get_image_features(**inputs)
        img_features = F.normalize(img_features, dim=-1)
    return img_features


def append_eval_jsonl(log_path, record):
    """Append one JSON record to a .jsonl file (utf-8)."""
    try:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


def build_eval_record(iteration_desc, target_id, source_text, target_text, stats_summary):
    """
    Build a compact eval record for logging.
    Only includes:
    - quality metrics (SSIM/PSNR/LPIPS) when available
    - source matching ratio (Top-1 equals source) per CLIP model
    - targeted hit ratio (Top-1/Top-3 equal the attacker's chosen target label)
    - SAM IoU per evaluated SAM model when available
    """
    ts = datetime.datetime.now().isoformat(timespec="seconds")
    record = {
        "time": ts,
        "iteration_desc": iteration_desc,
        "object_id": int(target_id),
        "source_text": source_text,
        "target_text": target_text,
        "datasets": {},
    }
    if not isinstance(stats_summary, dict):
        return record
    for ds_name, ds in stats_summary.items():
        ds_rec = {
            "valid_views": ds.get("valid_views", 0),
            "quality": ds.get("quality_metrics", {}),
            "source_match_ratio": {},
            "target_hit_top1": {},
            "target_hit_top3": {},
            "sam_iou": ds.get("sam_ious", {}) or {},
        }
        clip_models = ds.get("clip_models", {}) or {}
        for m_name, m_stats in clip_models.items():
            total = ds_rec["valid_views"] or m_stats.get("total_views", 0) or 0
            # Source matching ratio: Top-1 prediction equals source (higher => more "source-like")
            ds_rec["source_match_ratio"][m_name] = (
                (m_stats.get("source_in_top1", 0) / total * 100.0) if total else 0.0
            )
            # Targeted ASR: Top-1/Top-3 equal the attacker's chosen label. This is
            # what separates "the label is gone" from "the attacker chose the label".
            ds_rec["target_hit_top1"][m_name] = (
                (m_stats.get("target_in_top1", 0) / total * 100.0) if total else 0.0
            )
            ds_rec["target_hit_top3"][m_name] = (
                (m_stats.get("target_in_top3", 0) / total * 100.0) if total else 0.0
            )
            ds_rec.setdefault("source_out_top3", {})[m_name] = (
                (m_stats.get("source_not_in_top3", 0) / total * 100.0) if total else 0.0
            )
        record["datasets"][ds_name] = ds_rec
    return record

# Evaluation and visualization.

def perform_full_evaluation(iteration_desc, gaussians, scene, target_id, source_text, target_text, vocab_labels, eval_models, clip_mean, clip_std, device, pipe, bg_white, log_dict=None, save_local_path=None, initial_feat=None, lpips_fn=None, gt_mask_dir=None, sam_models=None, siglip_model=None, image_preprocessor=None, train_model_name=None, sam_render_in_scene=True, sam_select_by_gt=False, datasets=None):
    if log_dict is None: log_dict = {}
    preprocessor = image_preprocessor if image_preprocessor is not None else ImagePreprocessor(device)
    if image_preprocessor is None:
        image_preprocessor = ImagePreprocessor(device)
    if datasets is None:
        datasets = {"Train": scene.getTrainCameras()}
    target_mask_global = (gaussians.label_ids.squeeze() == target_id)
    stats_summary = {}

    if "Initial" in iteration_desc or "Final" in iteration_desc:
        print(f"\n[eval] {iteration_desc}")
    
    for ds_name, cameras in datasets.items():
        eval_cameras = cameras
        vote_stats = {m_name: {
            'source_not_in_top1': 0,  # Untargeted ASR Top-1: source not in top-1
            'source_not_in_top3': 0,  # Untargeted ASR Top-3: source not in top-3
            'source_in_top1': 0,      # For monitoring: source still in top-1 (attack failed)
            'source_in_top3': 0,      # For monitoring: source still in top-3
            'target_in_top1': 0,      # Targeted ASR Top-1: target in top-1
            'target_in_top3': 0,      # Targeted ASR Top-3: target in top-3
            'word_counts': {},        # Distribution of predicted labels
            'total_views': 0,
            'source_conf_sum': 0.0,   # Sum of source softmax confidence
            'target_conf_sum': 0.0,   # Sum of target softmax confidence
        } for m_name in eval_models}
        quality_metrics = {'ssim': 0.0, 'psnr': 0.0, 'lpips': 0.0}
        # Count only views where the attack actually changed the render (mse>0). When the
        # target object is off-screen, attack/clean full renders are identical -> mse=0 ->
        # calculate_psnr returns inf, which would poison the running PSNR average into inf.
        psnr_valid_views = 0
        sam_ious = {name: 0.0 for name in sam_models.keys()} if sam_models else {}
        siglip_stats = {
            'source_not_in_top1': 0,   # Untargeted ASR Top-1
            'source_not_in_top3': 0,   # Untargeted ASR Top-3
            'source_in_top1': 0,       # Attack failed
            'target_in_top1': 0,       # Targeted ASR Top-1: target in top-1
            'target_in_top3': 0,       # Targeted ASR Top-3: target in top-3
            'source_score_sum': 0.0    # Sum of source similarity scores (for monitoring)
        } if siglip_model else None
        
        valid_views = 0
        image_logged_flag = False 
        
        # Track each view's top-1 predictions.
        view_predictions = {m_name: [] for m_name in eval_models.keys()}
        
        with torch.no_grad():
            for cam in eval_cameras:
                gaussians.set_anchor_mask(cam.camera_center, cam.resolution_scale)
                view_visible_mask = prefilter_voxel(cam, gaussians).squeeze()
                isolation_mask = view_visible_mask & target_mask_global
                if not isolation_mask.any(): continue
                
                # Render object-only for CLIP/SigLIP; SAM follows sam_render_in_scene.
                render_pkg_attack = render(cam, gaussians, pipe, bg_white, visible_mask=view_visible_mask, object_mask=target_mask_global, training=False)
                img_attack = render_pkg_attack["render"]

                # Save each rendered frame immediately if save_local_path is provided.
                if save_local_path:
                    os.makedirs(save_local_path, exist_ok=True)
                    view_name = getattr(cam, 'image_name', f"view_{valid_views:04d}")
                    safe_name = os.path.basename(str(view_name))
                    if not safe_name.lower().endswith('.png'):
                        safe_name = os.path.splitext(safe_name)[0] + ".png"
                    out_path = os.path.join(save_local_path, safe_name)
                    save_image(img_attack, out_path)

                # Render the full scene for SAM only when SAM models are enabled.
                if sam_render_in_scene and sam_models:
                    render_pkg_attack_full = render(cam, gaussians, pipe, bg_white, visible_mask=view_visible_mask, object_mask=None, training=False)
                    img_attack_sam = render_pkg_attack_full["render"]
                else:
                    img_attack_sam = img_attack
                # Alpha marks the object for point sampling and quality metrics; no bbox crop.
                eval_alphas = render_pkg_attack.get("render_alphas")
                gt_obj_mask_eval = None
                
                # Try GT masks, mirroring compute_single_view.
                gt_mask_path = None
                if gt_mask_dir and os.path.exists(gt_mask_dir):
                    base_name = os.path.splitext(os.path.basename(cam.image_name))[0]
                    mask_name = base_name + ".png"
                    possible_path = os.path.join(gt_mask_dir, mask_name)
                    if os.path.exists(possible_path):
                        gt_mask_path = possible_path
                
                if gt_mask_path:
                    try:
                        mask_pil = Image.open(gt_mask_path).convert('L')
                        # Resize to current render size
                        if mask_pil.size != (img_attack_sam.shape[2], img_attack_sam.shape[1]):
                            mask_pil = mask_pil.resize((img_attack_sam.shape[2], img_attack_sam.shape[1]), Image.NEAREST)
                        mask_np = np.array(mask_pil)
                        
                        # Select only the current target_id region as the object mask.
                        gt_obj_mask_eval = torch.from_numpy(mask_np == target_id).float().to(device)
                            
                    except Exception as e:
                        print(f"[Warn] Failed to load GT mask {gt_mask_path}: {e}")
                
                # Fallback to render_alphas if GT not available
                if gt_obj_mask_eval is None and eval_alphas is not None:
                    obj_alpha_eval = eval_alphas.squeeze()
                    if obj_alpha_eval.dim() == 3:
                        obj_alpha_eval = obj_alpha_eval[0]
                    gt_obj_mask_eval = (obj_alpha_eval > 0.01).float()
                
                # [MODIFICATION] Force use of Rendered Alpha for SAM Prompt Sampling
                # This decouples the attack from external GT masks and ensures "what you see is what you get"
                # The GT mask logic above is kept only as a fallback or for reference if needed later, 
                # but here we override gt_obj_mask_eval with the rendered alpha mask.
                if eval_alphas is not None:
                     obj_alpha_eval = eval_alphas.squeeze()
                     if obj_alpha_eval.dim() == 3:
                         obj_alpha_eval = obj_alpha_eval[0]
                     gt_obj_mask_eval = (obj_alpha_eval > 0.01).float()

                # 2. Quality metrics: full attacked scene vs. original full scene.
                if initial_feat is not None:
                    render_pkg_attack_full = render(cam, gaussians, pipe, bg_white, visible_mask=view_visible_mask, object_mask=None, training=False)
                    img_attack_full = render_pkg_attack_full["render"]
                    current_feat = gaussians._anchor_feat[target_mask_global].clone()
                    gaussians._anchor_feat[target_mask_global] = initial_feat
                    render_pkg_clean_full = render(cam, gaussians, pipe, bg_white, visible_mask=view_visible_mask, object_mask=None, training=False)
                    img_clean_full = render_pkg_clean_full["render"]
                    gaussians._anchor_feat[target_mask_global] = current_feat

                    quality_metrics['ssim'] += ssim(img_attack_full.unsqueeze(0), img_clean_full.unsqueeze(0)).item()
                    psnr_val = calculate_psnr(img_attack_full, img_clean_full)
                    # Skip object-not-visible views (mse=0 -> inf); averaging them poisons PSNR to inf.
                    if psnr_val != float('inf'):
                        quality_metrics['psnr'] += psnr_val
                        psnr_valid_views += 1
                    if lpips_fn is not None:
                        quality_metrics['lpips'] += lpips_fn(img_attack_full.unsqueeze(0) * 2 - 1, img_clean_full.unsqueeze(0) * 2 - 1).mean().item()
                    
                    if not image_logged_flag:
                        img_np = img_attack_full.permute(1, 2, 0).detach().cpu().numpy()
                        img_np = np.clip(img_np, 0.0, 1.0)
                        img_uint8 = (img_np * 255).astype(np.uint8)
                        log_dict[f"Visual/{ds_name}_FullScene_ID{target_id}"] = swanlab.Image(img_uint8, caption=f"{iteration_desc} (Full Scene)")

                # CLIP ASR with each model's own preprocessing.
                # Run only when semantic evaluation models are enabled.
                if eval_models:
                    img_for_clip = img_attack.clone()
                    view_top1 = {}
                    view_source_conf = {}
                    for m_name, m_info in eval_models.items():
                        clip_model = m_info["model"]
                        vocab_features = m_info["vocab_features"]
                        model_preprocess = m_info.get("preprocess")
                        
                        # Use model-specific preprocessing when available; otherwise use the shared path.
                        if model_preprocess is not None:
                            # Convert tensor to PIL, apply model preprocessing, and return to tensor.
                            img_np = img_for_clip.permute(1, 2, 0).detach().cpu().numpy()
                            img_np = np.clip(img_np, 0.0, 1.0)
                            img_pil = Image.fromarray((img_np * 255).astype(np.uint8))
                            img_input = model_preprocess(img_pil).unsqueeze(0).to(img_for_clip.device)
                        else:
                            # Fallback to shared preprocessing.
                            img_input = preprocessor.process_for_clip(img_for_clip)
                        
                        img_feat = F.normalize(clip_model.encode_image(img_input), dim=-1)
                        logits = (100.0 * img_feat @ vocab_features.T)
                        probs = F.softmax(logits, dim=-1)
                        source_idx_clip = vocab_labels.index(source_text) if source_text in vocab_labels else -1
                        target_idx_clip = vocab_labels.index(target_text) if target_text and target_text in vocab_labels else -1
                        if source_idx_clip >= 0:
                            sc = probs[0, source_idx_clip].item()
                            vote_stats[m_name]['source_conf_sum'] += sc
                            view_source_conf[m_name] = sc
                        if target_idx_clip >= 0:
                            vote_stats[m_name]['target_conf_sum'] += probs[0, target_idx_clip].item()
                        values, indices = torch.topk(logits, k=3)
                        top3_labels = [vocab_labels[i] for i in indices[0].cpu().numpy()]
                        
                        top1_word = top3_labels[0]
                        top1_conf = probs[0, indices[0, 0]].item()
                        view_top1[m_name] = (top1_word, top1_conf)
                        
                        # Untargeted success: source is not top-1.
                        if top1_word.lower() != source_text.lower():
                            vote_stats[m_name]['source_not_in_top1'] += 1  # Attack success
                        else:
                            vote_stats[m_name]['source_in_top1'] += 1      # Attack failed
                        
                        # Top-3 ASR: Success if source NOT in top-3
                        source_in_top3 = source_text.lower() in [l.lower() for l in top3_labels]
                        if not source_in_top3:
                            vote_stats[m_name]['source_not_in_top3'] += 1  # Attack success
                        else:
                            vote_stats[m_name]['source_in_top3'] += 1      # Attack failed
                        
                        if target_text:
                            # Targeted success: target is top-1.
                            if top1_word.lower() == target_text.lower():
                                vote_stats[m_name]['target_in_top1'] += 1  # Attack success
                            
                            # Top-3 ASR: Success if target IS in top-3
                            target_in_top3 = target_text.lower() in [l.lower() for l in top3_labels]
                            if target_in_top3:
                                vote_stats[m_name]['target_in_top3'] += 1  # Attack success
                        
                        # Track predicted labels distribution (for analysis)
                        if top1_word not in vote_stats[m_name]['word_counts']:
                            vote_stats[m_name]['word_counts'][top1_word] = 0
                        vote_stats[m_name]['word_counts'][top1_word] += 1
                        
                        # Record this view's top-1 prediction before valid_views is updated.
                        view_idx = len(view_predictions[m_name])  # Current view index.
                        view_predictions[m_name].append({
                            'view_name': cam.image_name if hasattr(cam, 'image_name') else f"view_{view_idx}",
                            'top1': top1_word,
                            'top3': top3_labels[:3],
                            'source_match': top1_word.lower() == source_text.lower(),
                            'target_match': top1_word.lower() == target_text.lower() if target_text else False
                        })

                    # Print top-1 labels and confidence for this view.
                    view_name = cam.image_name if hasattr(cam, 'image_name') else f"view_{valid_views}"
                    parts = [f"{m}: {w} ({c:.3f})" for m, (w, c) in view_top1.items()]
                    src_avg = sum(view_source_conf.values()) / len(view_source_conf) if view_source_conf else 0.0
                    print(f"  [View {view_name}] " + " | ".join(parts) + f" | source_avg={src_avg:.3f}")
                
                # SigLIP evaluation.
                if siglip_model is not None:

                    siglip_model_obj, siglip_processor, _ = siglip_model["model"], siglip_model["processor"], siglip_model["tokenizer"]
                    siglip_vocab_features = siglip_model["vocab_features"]
                    img_for_siglip = img_for_clip.clone()
                    img_siglip_crop = img_for_siglip
                    
                    # Encode with SigLIP
                    siglip_img_feat = encode_siglip_image(siglip_model_obj, siglip_processor, img_siglip_crop, device)
                    siglip_logits = (siglip_img_feat @ siglip_vocab_features.T)
                    _, siglip_indices = torch.topk(siglip_logits, k=3)
                    siglip_top3 = [vocab_labels[i] for i in siglip_indices[0].cpu().numpy()]
                    
                    # Source similarity.
                    source_idx = vocab_labels.index(source_text) if source_text in vocab_labels else -1
                    
                    if source_idx >= 0:
                        source_score = siglip_logits[0, source_idx].item()
                        siglip_stats['source_score_sum'] += source_score
                    
                    siglip_top1 = siglip_top3[0]
                    
                    # SigLIP untargeted Top-1.
                    if siglip_top1.lower() != source_text.lower():
                        siglip_stats['source_not_in_top1'] += 1  # Attack success
                    else:
                        siglip_stats['source_in_top1'] += 1      # Attack failed
                    
                    # Top-3 ASR
                    siglip_source_in_top3 = source_text.lower() in [l.lower() for l in siglip_top3]
                    if not siglip_source_in_top3:
                        siglip_stats['source_not_in_top3'] += 1  # Attack success
                    
                    if target_text:
                        # SigLIP targeted Top-1.
                        if siglip_top1.lower() == target_text.lower():
                            siglip_stats['target_in_top1'] += 1  # Attack success
                        
                        # Top-3 ASR: Success if target IS in top-3
                        siglip_target_in_top3 = target_text.lower() in [l.lower() for l in siglip_top3]
                        if siglip_target_in_top3:
                            siglip_stats['target_in_top3'] += 1  # Attack success

                # SAM evaluation: full-frame resize to 1024, no bbox crop.
                # Run only when SAM models are enabled.
                if sam_models and gt_obj_mask_eval is not None:
                    img_attack_1024 = image_preprocessor._resize_sam(img_attack_sam.unsqueeze(0))
                    gt_mask_1024 = F.interpolate(
                        gt_obj_mask_eval.unsqueeze(0).unsqueeze(0),
                        size=(1024, 1024),
                        mode='nearest'
                    )
                    gt_mask_pad = (gt_mask_1024[0, 0] > 0.01).float()
                    # Shared prompt location: sample once and use it for clean and attack.
                    points_t, point_labels = sample_single_point_from_mask(
                        gt_mask_pad, scale=1.0, erosion_iterations=30, device=device
                    )
                    
                # Prepare clean image if initial features are available.
                img_clean_1024 = None
                if initial_feat is not None:
                    current_feat = gaussians._anchor_feat[target_mask_global].clone()
                    gaussians._anchor_feat[target_mask_global] = initial_feat
                    # SAM clean image uses full-scene rendering; CLIP uses object rendering.
                    obj_mask_clean = None if (sam_render_in_scene and sam_models) else target_mask_global
                    render_pkg_clean = render(cam, gaussians, pipe, bg_white, visible_mask=view_visible_mask, object_mask=obj_mask_clean, training=False)
                    img_clean = render_pkg_clean["render"]
                    gaussians._anchor_feat[target_mask_global] = current_feat
                    img_clean_1024 = image_preprocessor._resize_sam(img_clean.unsqueeze(0))

                # SAM loop stays outside initial_feat so attack-vs-GT can still run.
                if sam_models and gt_obj_mask_eval is not None:
                    img_sam_batch = img_attack_1024
                    local_sam_results = {}
                    clean_sam_result = None

                    for s_name, s_wrapper in sam_models.items():
                        # Attack prediction.
                        pred_mask_attack = s_wrapper.predict(
                            img_sam_batch,
                            points_t=points_t,
                            point_labels=point_labels,
                            gt_mask=gt_mask_pad,
                            select_best=True,
                            select_coarsest=False,
                            prefer_gt_mask=sam_select_by_gt
                        )
                        local_sam_results[s_name] = pred_mask_attack
                        
                        # Clean prediction and IoU computation.
                        iou_val = 0.0
                        if img_clean_1024 is not None:
                            pred_mask_clean = s_wrapper.predict(
                                img_clean_1024,
                                points_t=points_t,
                                point_labels=point_labels,
                                gt_mask=gt_mask_pad,
                                select_best=True,
                                select_coarsest=False,
                                prefer_gt_mask=sam_select_by_gt
                            )
                            # Save the first clean result for visualization.
                            if clean_sam_result is None: 
                                clean_sam_result = pred_mask_clean
                            
                            # Compute attack-vs-clean IoU.
                            with torch.no_grad():
                                iou_val = calculate_iou(pred_mask_attack, pred_mask_clean)
                        else:
                            # Fallback: Attack vs GT
                            with torch.no_grad():
                                iou_val = calculate_iou(pred_mask_attack, gt_mask_pad)
                        
                        sam_ious[s_name] += iou_val

                    def create_overlay_with_point(base_img_tensor, mask, point_tensor, green_mask=True):
                        vis = base_img_tensor.clone()
                        m = mask.squeeze() if mask.dim() > 2 else mask
                        mask_bool = m > 0.5
                        # Use solid color for mask region (not semi-transparent)
                        if green_mask:
                            vis[0, mask_bool] = 0.0
                            vis[1, mask_bool] = 1.0
                            vis[2, mask_bool] = 0.0
                        else:
                            vis[0, mask_bool] = 1.0
                            vis[1, mask_bool] = 0.0
                            vis[2, mask_bool] = 0.0
                        
                        point_x, point_y = int(point_tensor[0, 0, 0].item()), int(point_tensor[0, 0, 1].item())
                        marker_size = 12
                        
                        # Draw a Star/Cross Marker
                        # Vertical line
                        for dy in range(-marker_size, marker_size + 1):
                             py, px = point_y + dy, point_x
                             if 0 <= py < vis.shape[1] and 0 <= px < vis.shape[2]:
                                 vis[0, py, px] = 1.0; vis[1, py, px] = 0.0; vis[2, py, px] = 0.0
                        # Horizontal line
                        for dx in range(-marker_size, marker_size + 1):
                             py, px = point_y, point_x + dx
                             if 0 <= py < vis.shape[1] and 0 <= px < vis.shape[2]:
                                 vis[0, py, px] = 1.0; vis[1, py, px] = 0.0; vis[2, py, px] = 0.0
                        # Diagonal 1
                        for d in range(-marker_size//2, marker_size//2 + 1):
                             py, px = point_y + d, point_x + d
                             if 0 <= py < vis.shape[1] and 0 <= px < vis.shape[2]:
                                 vis[0, py, px] = 1.0; vis[1, py, px] = 0.0; vis[2, py, px] = 0.0
                        # Diagonal 2
                        for d in range(-marker_size//2, marker_size//2 + 1):
                             py, px = point_y + d, point_x - d
                             if 0 <= py < vis.shape[1] and 0 <= px < vis.shape[2]:
                                 vis[0, py, px] = 1.0; vis[1, py, px] = 0.0; vis[2, py, px] = 0.0

                        return (np.clip(vis.detach().cpu().permute(1, 2, 0).numpy(), 0, 1) * 255).astype(np.uint8)

                    if not image_logged_flag:
                        for s_name, p_mask in local_sam_results.items():
                            caption_text = f"{iteration_desc} {s_name} Point@({int(points_t[0,0,0])},{int(points_t[0,0,1])})"
                            overlay_img = create_overlay_with_point(img_attack_1024[0], p_mask, point_tensor=points_t, green_mask=True)
                            
                            # Clean overlay
                            if img_clean_1024 is not None and clean_sam_result is not None:
                                # For individual model eval, we need to re-run clean prediction or store it
                                # But here we just want to show Clean vs Attack side-by-side
                                # Let's re-predict clean for this specific model if it wasn't the first one
                                # Or simpler: just show attack result here, and use the comparison chart below for side-by-side
                                pass

                            # [Modification] Show Clean vs Attack side-by-side for EACH model
                            # Re-predict clean mask for this specific model to ensure accurate comparison
                            if img_clean_1024 is not None:
                                with torch.no_grad():
                                    curr_clean_mask = s_wrapper.predict(
                                        img_clean_1024,
                                        points_t=points_t,
                                        point_labels=point_labels,
                                        gt_mask=gt_mask_pad,
                                        select_best=True,
                                        select_coarsest=False,
                                        prefer_gt_mask=sam_select_by_gt
                                    )
                                clean_overlay_curr = create_overlay_with_point(img_clean_1024[0], curr_clean_mask, points_t, green_mask=True)
                                
                                # Combine side-by-side
                                h, w = clean_overlay_curr.shape[:2]
                                combined_img = np.zeros((h, w * 2 + 10, 3), dtype=np.uint8)
                                combined_img[:, :w] = clean_overlay_curr
                                combined_img[:, w:w+10] = 255 # White separator
                                combined_img[:, w+10:] = overlay_img
                                
                                log_dict[f"SAM_Eval/{ds_name}_{s_name}_ID{target_id}"] = swanlab.Image(
                                    combined_img, 
                                    caption=f"{iteration_desc} {s_name} | Left: Clean | Right: Attack"
                                )
                            else:
                                # Fallback to attack only if no clean image available
                                log_dict[f"SAM_Eval/{ds_name}_{s_name}_ID{target_id}"] = swanlab.Image(
                                    overlay_img, 
                                    caption=caption_text
                                )
                        # Same prompt: side-by-side clean vs attack comparison.
                        if img_clean_1024 is not None and clean_sam_result is not None:
                            s_name_first = next(iter(sam_models.keys()))
                            attack_mask = local_sam_results[s_name_first]
                            clean_overlay = create_overlay_with_point(img_clean_1024[0], clean_sam_result, points_t, green_mask=True)
                            attack_overlay = create_overlay_with_point(img_attack_1024[0], attack_mask, points_t, green_mask=False)
                            h, w = clean_overlay.shape[:2]
                            compare_img = np.zeros((h, w * 2 + 10, 3), dtype=np.uint8)
                            compare_img[:, :w] = clean_overlay
                            compare_img[:, w:w+10] = 255
                            compare_img[:, w+10:] = attack_overlay
                            pt_str = f"({int(points_t[0,0,0])},{int(points_t[0,0,1])})"
                            log_dict[f"SAM_Prompt_Compare/{ds_name}_Clean_vs_Attack_ID{target_id}"] = swanlab.Image(
                                compare_img,
                                caption=f"{iteration_desc} Same prompt {pt_str} | Left: Clean | Right: Attack"
                            )
                        image_logged_flag = True
                
                # Log only the first valid full-scene image per dataset.
                if (initial_feat is not None or (sam_models and gt_obj_mask_eval is not None)):
                    image_logged_flag = True

                valid_views += 1
        
        if valid_views == 0: continue
        for m_name in eval_models: vote_stats[m_name]['total_views'] = valid_views
        
        # Summarize this dataset.
        dataset_stats = {
            'valid_views': valid_views,
            'clip_models': vote_stats,
            'source_conf_avg': {m: (vote_stats[m]['source_conf_sum'] / valid_views) if valid_views > 0 else 0.0 for m in vote_stats},
            'target_conf_avg': {m: (vote_stats[m]['target_conf_sum'] / valid_views) if valid_views > 0 else 0.0 for m in vote_stats},
            'sam_ious': {s_name: sam_ious[s_name] / valid_views for s_name in sam_models.keys()} if sam_models and valid_views > 0 else {},
            'siglip': {
                'source_not_in_top1': siglip_stats['source_not_in_top1'],
                'source_not_in_top3': siglip_stats['source_not_in_top3'],
                'source_in_top1': siglip_stats['source_in_top1'],
                'source_score_avg': siglip_stats['source_score_sum'] / valid_views,
                'total_views': valid_views
            } if siglip_stats and valid_views > 0 else {},
            'quality_metrics': {
                'ssim': quality_metrics['ssim'] / valid_views if valid_views > 0 else 0.0,
                'psnr': quality_metrics['psnr'] / psnr_valid_views if psnr_valid_views > 0 else 0.0,
                'lpips': quality_metrics['lpips'] / valid_views if valid_views > 0 else 0.0
            } if initial_feat is not None else {}
        }
        stats_summary[ds_name] = dataset_stats

        # SwanLab grouped charts.
        
        # Visual quality.
        if initial_feat is not None:
            log_dict[f"1_Visual_Quality/SSIM_{ds_name}"] = quality_metrics['ssim'] / valid_views
            log_dict[f"1_Visual_Quality/PSNR_{ds_name}"] = (quality_metrics['psnr'] / psnr_valid_views) if psnr_valid_views > 0 else 0.0
            log_dict[f"1_Visual_Quality/LPIPS_{ds_name}"] = quality_metrics['lpips'] / valid_views

        # Untargeted ASR Top-1.
        for m_name, stats in vote_stats.items():
            log_dict[f"2_Untargeted_ASR_Top1_{ds_name}/{m_name}"] = (stats['source_not_in_top1'] / valid_views) * 100
        
        # Untargeted ASR Top-3.
        for m_name, stats in vote_stats.items():
            log_dict[f"3_Untargeted_ASR_Top3_{ds_name}/{m_name}"] = (stats['source_not_in_top3'] / valid_views) * 100
        
        # Targeted ASR Top-1.
        if target_text:
            for m_name, stats in vote_stats.items():
                log_dict[f"7_Targeted_ASR_Top1_{ds_name}/{m_name}"] = (stats['target_in_top1'] / valid_views) * 100
        
        # Targeted ASR Top-3.
        if target_text:
            for m_name, stats in vote_stats.items():
                log_dict[f"8_Targeted_ASR_Top3_{ds_name}/{m_name}"] = (stats['target_in_top3'] / valid_views) * 100
        
        # Charts 10-11: Source Still Detected (Attack Failed, lower is better)
        for m_name, stats in vote_stats.items():
            log_dict[f"4_Source_In_Top1_{ds_name}/{m_name}"] = (stats['source_in_top1'] / valid_views) * 100
        
        # SigLIP
        if siglip_stats and valid_views > 0:
            log_dict[f"2_Untargeted_ASR_Top1_{ds_name}/SigLIP"] = (siglip_stats['source_not_in_top1'] / valid_views) * 100
            log_dict[f"3_Untargeted_ASR_Top3_{ds_name}/SigLIP"] = (siglip_stats['source_not_in_top3'] / valid_views) * 100
            log_dict[f"4_Source_In_Top1_{ds_name}/SigLIP"] = (siglip_stats['source_in_top1'] / valid_views) * 100
            log_dict[f"5_SigLIP_Scores/Source_{ds_name}"] = siglip_stats['source_score_sum'] / valid_views
            if target_text:
                log_dict[f"7_Targeted_ASR_Top1_{ds_name}/SigLIP"] = (siglip_stats['target_in_top1'] / valid_views) * 100
                log_dict[f"8_Targeted_ASR_Top3_{ds_name}/SigLIP"] = (siglip_stats['target_in_top3'] / valid_views) * 100
            
        # SAM IoU
        if sam_models:
            for s_name in sam_models.keys():
                log_dict[f"6_SAM_IoU_{ds_name}/{s_name}"] = sam_ious[s_name] / valid_views
        
        # Brief summary; print train-view confidence only for Initial/Final.
        if (train_model_name and train_model_name in vote_stats and 
            ("Initial" in iteration_desc or "Final" in iteration_desc)):
            src_avg = vote_stats[train_model_name]['source_conf_sum'] / valid_views if valid_views > 0 else 0.0
            tgt_avg = vote_stats[train_model_name]['target_conf_sum'] / valid_views if valid_views > 0 else 0.0
            print(f"  [{ds_name}] {train_model_name} confidence: source_avg={src_avg:.4f} target_avg={tgt_avg:.4f}")

    return log_dict, stats_summary

# Main loop.

def run_clip_attack(args):
    # Load models.
    device = torch.device("cuda")
    cfg_path = os.path.join(args.model_path, "cfg_args")
    with open(cfg_path, 'r') as f:
        cfg_txt = f.read().strip()
        # cfg_args is usually serialized as argparse.Namespace(...).
        try:
            parsed = eval(cfg_txt, {"Namespace": argparse.Namespace})
        except NameError:
            # Some environments store a simpler dict-like string.
            parsed = ast.literal_eval(cfg_txt)
        train_args = dotdict(vars(parsed) if hasattr(parsed, "__dict__") else parsed)
    if args.source_path: train_args.source_path = args.source_path
    
    scene = Scene(train_args, GaussianModel(**train_args.model_config['kwargs']), load_iteration=searchForMaxIteration(os.path.join(args.model_path, "point_cloud")), shuffle=False)
    gaussians = scene.gaussians
    gaussians.load_ply(args.input_ply)
    for p in [gaussians._anchor, gaussians._scaling, gaussians._rotation, gaussians._offset]: p.requires_grad_(False)
    
    # CLIP
    # Auto-select model path based on model name if default path doesn't exist
    if args.clip_model_path == "models/open_clip_model.safetensors" or not os.path.exists(args.clip_model_path):
        model_path_map = {
            "ViT-B-16": "models/open_clip_vit_b_16.safetensors",
            "ViT-H-14": "models/open_clip_vit_h_14.safetensors",
            "RN50": "models/RN50.safetensors"
        }
        if args.clip_model_name in model_path_map:
            args.clip_model_path = model_path_map[args.clip_model_name]
    
    print(f"\n{'='*70}")
    print(f"[CLIP train] Loading source CLIP model...")
    print(f"{'='*70}")
    print(f"[CLIP train] Model name: {args.clip_model_name}")
    print(f"[CLIP train] Model path: {args.clip_model_path}")
    if getattr(args, 'share_source_clip', False):
        clip_model = None  # filled after eval models are loaded
    else:
        clip_model, _ = load_local_clip(args.clip_model_name, args.clip_model_path, device)
    print(f"[CLIP train] Loaded {args.clip_model_name}; using it for training loss")
    print(f"{'='*70}\n")
    clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1).to(device)
    clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1).to(device)

    # SAM source model.
    sam_train_wrapper = None
    if args.lambda_sam > 0 and not (args.sam_train_checkpoint and os.path.exists(args.sam_train_checkpoint)):
        raise FileNotFoundError(
            f"--lambda_sam {args.lambda_sam} needs the SAM checkpoint for the segmentation loss, but "
            f"'{args.sam_train_checkpoint}' was not found. Download it (see README, Checkpoints) or pass "
            f"--lambda_sam 0 to run without L_sam.")
    if args.sam_train_checkpoint and os.path.exists(args.sam_train_checkpoint):
        print(f"\n[SAM train] Loading model: {args.sam_train_checkpoint} (lambda_sam={args.lambda_sam})")
        sam_train_wrapper = SAMWrapper.load(args.sam_train_type, args.sam_train_checkpoint, device)
    else:
        print(f"\n[SAM] Source checkpoint not found ({args.sam_train_checkpoint or 'None'}); SAM loss/metrics are skipped during training\n")

    # SAM evaluation models.
    sam_models = load_sam_models_for_eval(args, device)
    if sam_models:
        print(f"[SAM eval] Loaded: {', '.join(sam_models.keys())}")
    else:
        print(f"[SAM eval] No valid SAM checkpoints found; SAM evaluation will be skipped")
    
    # CLIP evaluation models.
    eval_models = {}
    eval_models_config = {
        "RN50": {"path": "models/RN50.safetensors"},
        "ViT-B-16": {"path": "models/open_clip_vit_b_16.safetensors"},
        "ViT-L-14": {"path": "models/open_clip_pytorch_model.bin"},
        "ViT-H-14": {"path": "models/open_clip_vit_h_14.safetensors"}
    }
    for m_name, config in eval_models_config.items():
        model_path = config["path"]
        if os.path.exists(model_path):
            try:
                m, preprocess_fn = load_local_clip(m_name, model_path, device)
                eval_models[m_name] = {"model": m, "path": model_path, "preprocess": preprocess_fn}
            except Exception as e:
                print(f"[CLIP] Failed to load {m_name}: {e}")
    
    if eval_models:
        print(f"[CLIP eval] Loaded: {', '.join(eval_models.keys())}")
    else:
        print(f"[CLIP eval] No valid CLIP checkpoints found; CLIP evaluation will be skipped")
        
    # Vocabulary.
    with open(args.vocab_path, 'r') as f: vocab_labels = [line.strip() for line in f if line.strip()]
    for m_name in eval_models:
        feats = []
        for label in vocab_labels: feats.append(encode_text_ensemble(eval_models[m_name]["model"], label, device))
        eval_models[m_name]["vocab_features"] = torch.cat(feats, dim=0)
    
    # SigLIP for optional evaluation/training.
    siglip_model = None
    if args.siglip_path and SIGLIP_AVAILABLE and os.path.exists(args.siglip_path):
        try:
            siglip_m, siglip_proc, siglip_tok = load_siglip_model(args.siglip_path, device)
            siglip_vocab_feats = encode_siglip_text(siglip_m, siglip_tok, vocab_labels, device)
            siglip_model = {"model": siglip_m, "processor": siglip_proc, "tokenizer": siglip_tok, "vocab_features": siglip_vocab_feats}
        except Exception as e:
            print(f"[SigLIP] Failed to load: {e}")
    elif args.siglip_path and not os.path.exists(args.siglip_path):
        print(f"[SigLIP] Path does not exist: {args.siglip_path}")
    
    if clip_model is None:
        assert eval_models[args.clip_model_name]['path'] == args.clip_model_path, 'checkpoint mismatch'
        clip_model = eval_models[args.clip_model_name]['model']
        print(f'[CLIP train] sharing eval model {args.clip_model_name} ({args.clip_model_path})')
    # Semantic model used for training.
    print(f"\n[semantic] {args.semantic_model} lambda_semantic={args.lambda_semantic} T={args.loss_temperature}")
    if args.semantic_model == "clip":
        print(f"[semantic] Training with CLIP model: {args.clip_model_name}")
        semantic_wrapper = SemanticModelWrapper.from_clip_model(clip_model, device)
    elif args.semantic_model == "siglip":
        if siglip_model is None:
            print("[warning] --semantic_model=siglip but SigLIP was not loaded; falling back to CLIP")
            semantic_wrapper = SemanticModelWrapper.from_clip_model(clip_model, device)
        else:
            semantic_wrapper = SemanticModelWrapper.from_siglip(
                siglip_model["model"], siglip_model["processor"], siglip_model["tokenizer"], device
            )
    else:
        raise ValueError(f"Invalid semantic_model: {args.semantic_model}")

    attack_map = load_json_config(args.attack_config_path)
    pipe = Pipe()
    bg_white = torch.tensor([1, 1, 1], dtype=torch.float32, device="cuda")
    lpips_fn = LPIPS(net_type='vgg').to(device)
    image_preprocessor = ImagePreprocessor(device)

    attack_items = list(attack_map.items())
    if getattr(args, 'only_ids', ''):
        _keep = {x.strip() for x in args.only_ids.split(',') if x.strip()}
        attack_items = [kv for kv in attack_items if kv[0] in _keep]
    if args.max_objects > 0:
        attack_items = attack_items[:args.max_objects]
        print(f"[hint] Attacking only the first {args.max_objects} objects")

    # Collect all object comparison data
    all_objects_comparison = []

    for obj_idx, (target_id_str, config) in enumerate(attack_items):
        target_id = int(target_id_str)
        source_text = config['source']
        target_text = config['target']
        eval_jsonl_path = os.path.join(args.output_dir, f"eval_metrics_id{target_id}.jsonl")
        
        # Determine the ground-truth mask directory for the current scene. By
        # default, 3DOVS-style inputs store masks under source_path/object_mask;
        # callers can override this with args.gt_mask_dir for custom layouts.
        
        current_gt_mask_dir = None
        if args.source_path:
             # Construct default: source_path/object_mask
             # e.g. datasets/3dovs/bed/object_mask
             candidate = os.path.join(args.source_path, "object_mask")
             if os.path.exists(candidate):
                 current_gt_mask_dir = candidate
             else:
                 print(f"[Warning] GT mask directory not found at {candidate}")
        
        # Reset the scene from the original PLY for each object.
        gaussians.load_ply(args.input_ply)
        for p in [gaussians._anchor, gaussians._scaling, gaussians._rotation, gaussians._offset]: 
            p.requires_grad_(False)
        gaussians._anchor_feat.requires_grad_(True)
        
        target_mask = (gaussians.label_ids.squeeze() == target_id)
        if not target_mask.any(): 
            print(f"[skip] No Gaussians for target_id={target_id}")
            continue
        print(f"\n[object {obj_idx+1}/{len(attack_items)}] ID={target_id} {source_text}->{target_text} gaussians={target_mask.sum().item()}")
        
        swanlab_init(args.use_swanlab, args.swanlab_project, f"{args.swanlab_run_name}_ID{target_id}", vars(args))
        if getattr(args, 'seed', -1) >= 0:
            random.seed(args.seed); np.random.seed(args.seed)
            torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
        _t_obj0 = time.time()
        
        # [VOCAB TEXT FEATURES FOR CE LOSS]
        vocab_features_train = semantic_wrapper.encode_text(vocab_labels)
        optimizer = torch.optim.Adam([gaussians._anchor_feat], lr=args.lr)
        initial_feat = gaussians._anchor_feat[target_mask].clone().detach()
        
        # --- Construct Eval Set (Replicate logic from generate_eval_dataset.py) ---
        eval_cameras = []
        datasets = {} # Initialize datasets for evaluation
        
        eval_dir = os.path.join(args.source_path, "eval") if args.source_path else None
        
        eval_json_path = os.path.join(eval_dir, "eval_cameras.json") if eval_dir else None
        
        if eval_json_path and os.path.exists(eval_json_path):
            print(f"[Eval] Found eval_cameras.json at {eval_json_path}")
            with open(eval_json_path, 'r') as f:
                json_cams = json.load(f)
            
            for jc in json_cams:
                # Load image
                img_name = jc['img_name']
                img_path = os.path.join(eval_dir, f"{img_name}.png")
                if not os.path.exists(img_path):
                    img_path = os.path.join(eval_dir, f"{img_name}.jpg")
                
                if os.path.exists(img_path):
                    pil_img = Image.open(img_path)
                else:
                    pil_img = Image.new('RGB', (jc['width'], jc['height']), (0, 0, 0))
                
                # Create Camera
                R = np.array(jc['R'], dtype=np.float32)
                T = np.array(jc['T'], dtype=np.float32)
                width = jc['width']
                height = jc['height']
                
                # Assume center principle point
                Cx = width / 2.0
                Cy = height / 2.0
                
                cam = Camera(
                    resolution=(width, height),
                    colmap_id=jc['id'],
                    R=R,
                    T=T,
                    Cx=Cx,
                    Cy=Cy,
                    FoVx=jc['fovx'],
                    FoVy=jc['fovy'],
                    image=pil_img,
                    alpha_mask=None,
                    image_name=jc['img_name'],
                    image_path=img_path,
                    resolution_scale=1.0,
                    uid=jc['id'],
                    data_device=device
                )
                eval_cameras.append(cam)
            
            print(f"[Eval] Loaded {len(eval_cameras)} cameras from json")
            datasets["Eval"] = eval_cameras
            
            # Keep train-set bookkeeping for compatibility, but final reported
            # metrics use held-out/evaluation views.
            # print("[Eval] Also evaluating on the train set")
            # datasets["Train"] = scene.getTrainCameras()
        else:
            print("[Eval] eval_cameras.json not found; trying Test Set")
            test_cams = scene.getTestCameras()
            if len(test_cams) > 0:
                datasets["Test"] = test_cams
            else:
                print("[Eval] Test Set is empty; evaluation cannot run without Train Set fallback")
                # datasets["Train"] = scene.getTrainCameras()
        # --------------------------------------------------------------------------

        # Step 0 Eval
        log_data_init = {}
        log_data_init, initial_stats = perform_full_evaluation(
            "Step 0 (Initial)", gaussians, scene, target_id, 
            source_text, target_text, vocab_labels, eval_models, 
            clip_mean, clip_std, device, pipe, bg_white, log_data_init,
            initial_feat=initial_feat,
            lpips_fn=lpips_fn,
            gt_mask_dir=current_gt_mask_dir,
            sam_models=sam_models,
            siglip_model=siglip_model,
            image_preprocessor=image_preprocessor,
            train_model_name=args.clip_model_name,
            sam_render_in_scene=args.sam_render_in_scene,
            sam_select_by_gt=args.sam_select_by_gt,
            datasets=datasets,
        )
        append_eval_jsonl(
            eval_jsonl_path,
            build_eval_record("Step 0 (Initial)", target_id, source_text, target_text, initial_stats),
        )
        if args.use_swanlab:
            log_data_init["Training/learning_rate"] = args.lr
            log_data_init["Training/grad_norm"] = 0.0
            log_data_init["Training/feat_norm"] = gaussians._anchor_feat[target_mask].norm().item()
        swanlab_log_dict(log_data_init, step=0, minimal=args.swanlab_minimal, enabled=args.use_swanlab)

        train_cameras = scene.getTrainCameras()
        if args.enable_train_novel_views and (args.train_novel_translation_std > 0 or args.train_novel_rotation_std > 0):
            perturbed_train_cameras = build_perturbed_cameras(
                train_cameras, args.train_novel_num_perturbations,
                args.train_novel_translation_std, args.train_novel_rotation_std
            )
            if len(perturbed_train_cameras) > 0:
                train_cameras = train_cameras + perturbed_train_cameras
        n_cameras = len(train_cameras)
        view_loss_history = {i: float("inf") for i in range(n_cameras)}

        loss_calculator = AttackLossCalculator(
            args, semantic_wrapper, sam_train_wrapper, lpips_fn, device,
            image_preprocessor=image_preprocessor,
        )

        if getattr(args, "random_background", False):
            print(f"\n[INFO] Random Background Enabled: prob={args.random_bg_prob*100:.0f}% brightness={args.random_bg_brightness}x")

        torch.cuda.synchronize(); _t_loop0 = time.time(); _t_eval_loop = 0.0
        progress_bar = tqdm(range(args.iterations), desc=f"ID {target_id}")
        
        # Track metrics history for comparison at save points
        last_save_metrics = {}
        
        for iteration in progress_bar:
            optimizer.zero_grad()
            # Randomly train on one view from the highest-loss top_k_ratio subset.
            top_k = max(1, int(n_cameras * args.top_k_ratio))
            sorted_views = sorted(view_loss_history.items(), key=lambda x: x[1], reverse=True)
            top_k_indices = [idx for idx, _ in sorted_views[:top_k]]
            selected_cam_idx = random.choice(top_k_indices)
            cam = train_cameras[selected_cam_idx]
            orig_feat = gaussians._anchor_feat.clone()
            
            # --- Pass current_gt_mask_dir to compute_single_view via args modification or context ---
            # Hack: Temporarily update args.gt_mask_dir for this object iteration
            # Ideally AttackLossCalculator should take gt_mask_dir as init arg or compute_single_view arg
            # But compute_single_view signature is fixed-ish.
            # Let's just update args.gt_mask_dir since it's used inside compute_single_view via self.args
            original_gt_mask_dir = getattr(args, 'gt_mask_dir', None)
            args.gt_mask_dir = current_gt_mask_dir

            should_return_images = (
                (iteration + 1) % args.save_every == 0
                and args.use_swanlab
                and not args.swanlab_minimal
            )
            result = loss_calculator.compute_single_view(
                cam, gaussians, pipe, bg_white,
                initial_feat, orig_feat, target_mask, source_text, target_text,
                vocab_features_train, vocab_labels,
                return_images=should_return_images,
                target_id=target_id,
            )
            if len(result) == 3:
                total_loss, loss_dict, train_image_dict = result
            else:
                total_loss, loss_dict = result
                train_image_dict = None

            # Restore
            args.gt_mask_dir = original_gt_mask_dir

            view_loss_history[selected_cam_idx] = loss_dict["total"]
            total_loss.backward()

            with torch.no_grad():
                gaussians._anchor_feat.grad[~target_mask] = 0.0

            optimizer.step()

            # Progress bar and optional SwanLab logging.
            if iteration % 10 == 0:
                current_lr = optimizer.param_groups[0]['lr']
                postfix_dict = {
                    "Vis": f"{loss_dict['visual']:.4f}",
                    "LR": f"{current_lr:.5f}"
                }
                if args.lambda_semantic > 0:
                    postfix_dict[args.semantic_model.upper()] = f"{loss_dict['semantic']:.4f}"
                if args.lambda_sam > 0:
                    postfix_dict["SAM"] = f"{loss_dict['sam']:.4f}"
                    postfix_dict["SAM_IoU"] = f"{loss_dict['sam_iou']:.3f}"
                postfix_dict["Total"] = f"{loss_dict['total']:.4f}"
                progress_bar.set_postfix(postfix_dict)

                if args.use_swanlab:
                    with torch.no_grad():
                        grad_norm = gaussians._anchor_feat.grad[target_mask].norm().item()
                        feat_norm = gaussians._anchor_feat[target_mask].norm().item()
                    log_data = {
                        "10_Loss_Components/Total": loss_dict["total"],
                        "10_Loss_Components/Semantic": loss_dict["semantic"],
                        "10_Loss_Components/Visual": loss_dict["visual"],
                        "10_Loss_Components/SAM": loss_dict["sam"],
                        "10_Loss_Components/SAM_IoU_attack_vs_clean": loss_dict["sam_iou"],
                        "11_Training_Dynamics/LR": current_lr,
                        "11_Training_Dynamics/Grad_Norm": grad_norm,
                        "11_Training_Dynamics/Feat_Norm": feat_norm,
                    }
                    swanlab_log_dict(log_data, step=iteration, minimal=args.swanlab_minimal, enabled=args.use_swanlab)
            
            if (iteration + 1) % args.save_every == 0:
                _te0 = time.time()
                log_data = {}
                
                log_data, stats_summary = perform_full_evaluation(
                    f"Step {iteration+1}", gaussians, scene, target_id,
                    source_text, target_text, vocab_labels, eval_models,
                    clip_mean, clip_std, device, pipe, bg_white, log_data,
                    initial_feat=initial_feat,
                    lpips_fn=lpips_fn,
                    gt_mask_dir=current_gt_mask_dir,
                    sam_models=sam_models,
                    siglip_model=siglip_model,
                    image_preprocessor=image_preprocessor,
                    sam_render_in_scene=args.sam_render_in_scene,
                    sam_select_by_gt=args.sam_select_by_gt,
                    datasets=datasets,
                )
                if train_image_dict is not None:
                    step = iteration + 1
                    for k, v in train_image_dict.items():
                        log_data[f"{k}_Step{step}_ID{target_id}"] = v
                append_eval_jsonl(
                    eval_jsonl_path,
                    build_eval_record(f"Step {iteration+1}", target_id, source_text, target_text, stats_summary),
                )
                swanlab_log_dict(log_data, step=iteration + 1, minimal=args.swanlab_minimal, enabled=args.use_swanlab)
                
                # Update last_save_metrics for the next comparison.
                for ds_name in stats_summary.keys():
                    if ds_name not in stats_summary:
                        continue
                    current_stats = stats_summary[ds_name]
                    if ds_name not in last_save_metrics:
                        last_save_metrics[ds_name] = {}
                    for model_name, model_stats in current_stats['clip_models'].items():
                        if model_name not in last_save_metrics[ds_name]:
                            last_save_metrics[ds_name][model_name] = {}
                        last_save_metrics[ds_name][model_name]['asr'] = (model_stats['source_not_in_top1'] / current_stats['valid_views'] * 100) if current_stats['valid_views'] > 0 else 0.0
                        if target_text:
                            last_save_metrics[ds_name][model_name]['targeted_asr'] = (model_stats.get('target_in_top1', 0) / current_stats['valid_views'] * 100) if current_stats['valid_views'] > 0 else 0.0
                    if 'siglip' in current_stats and current_stats['siglip']:
                        siglip_stats = current_stats['siglip']
                        if 'SigLIP' not in last_save_metrics[ds_name]:
                            last_save_metrics[ds_name]['SigLIP'] = {}
                        last_save_metrics[ds_name]['SigLIP']['asr'] = (siglip_stats['source_not_in_top1'] / siglip_stats['total_views'] * 100) if siglip_stats['total_views'] > 0 else 0.0
                        if target_text:
                            last_save_metrics[ds_name]['SigLIP']['targeted_asr'] = (siglip_stats.get('target_in_top1', 0) / siglip_stats['total_views'] * 100) if siglip_stats['total_views'] > 0 else 0.0
                    if 'sam_ious' in current_stats and current_stats['sam_ious']:
                        for sam_name, mean_iou in current_stats['sam_ious'].items():
                            if sam_name not in last_save_metrics[ds_name]:
                                last_save_metrics[ds_name][sam_name] = {}
                            last_save_metrics[ds_name][sam_name]['iou'] = mean_iou
                
                print(f"  [Checkpoint {iteration+1}] evaluation complete")
                _t_eval_loop += time.time() - _te0
        
    # Final
        torch.cuda.synchronize(); _t_loop1 = time.time()
        log_data_final = {}
        log_data_final, final_stats = perform_full_evaluation(
            "Final", gaussians, scene, target_id, 
            source_text, target_text, vocab_labels, eval_models, 
            clip_mean, clip_std, device, pipe, bg_white, 
            log_dict=log_data_final,
            save_local_path=args.output_dir,
            initial_feat=initial_feat,
            lpips_fn=lpips_fn,
            gt_mask_dir=current_gt_mask_dir,
            sam_models=sam_models,
            siglip_model=siglip_model,
            image_preprocessor=image_preprocessor,
            train_model_name=args.clip_model_name,
            sam_render_in_scene=args.sam_render_in_scene,
            sam_select_by_gt=args.sam_select_by_gt,
            datasets=datasets,
        )
        append_eval_jsonl(
            eval_jsonl_path,
            build_eval_record("Final", target_id, source_text, target_text, final_stats),
        )
        swanlab_log_dict(log_data_final, minimal=args.swanlab_minimal, enabled=args.use_swanlab)
        _t_fin = time.time()
        with torch.no_grad():
            _rel = ((gaussians._anchor_feat[target_mask] - initial_feat).norm(dim=1)
                    / initial_feat.norm(dim=1).clamp_min(1e-12))
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, f'timing_id{target_id}.json'), 'w') as _f:
            json.dump({'object_id': target_id, 'iterations': args.iterations, 'seed': args.seed,
                       'clip_model': args.clip_model_name, 'clip_sha256': file_sha256(args.clip_model_path),
                       'top_k_ratio': args.top_k_ratio,
                       'init_eval_s': _t_loop0 - _t_obj0, 'loop_s': _t_loop1 - _t_loop0,
                       'loop_eval_s': _t_eval_loop, 'loop_train_s': _t_loop1 - _t_loop0 - _t_eval_loop,
                       'final_eval_s': _t_fin - _t_loop1,
                       'train_it_per_s': args.iterations / max(_t_loop1 - _t_loop0 - _t_eval_loop, 1e-9),
                       'rel_delta_median': _rel.median().item(), 'rel_delta_p95': _rel.quantile(0.95).item(),
                       'gpu': torch.cuda.get_device_name(0)}, _f, indent=2)
        
        # Final output: train-view source/target mean confidence change.
        train_model = args.clip_model_name
        if "Train" in initial_stats and "Train" in final_stats and train_model:
            init_data = initial_stats["Train"]
            final_data = final_stats["Train"]
            init_src = init_data.get('source_conf_avg', {}).get(train_model, 0.0)
            final_src = final_data.get('source_conf_avg', {}).get(train_model, 0.0)
            init_tgt = init_data.get('target_conf_avg', {}).get(train_model, 0.0)
            final_tgt = final_data.get('target_conf_avg', {}).get(train_model, 0.0)
            delta_src = final_src - init_src
            delta_tgt = final_tgt - init_tgt
            print(f"\n  [ID {target_id}] train-view ({train_model}) mean confidence change:")
            print(f"    Source: {init_src:.4f} -> {final_src:.4f}  (delta={delta_src:+.4f})")
            print(f"    Target: {init_tgt:.4f} -> {final_tgt:.4f}  (delta={delta_tgt:+.4f})")
        
        # Save simplified comparison to JSON (per object)
        # Only keep essential metrics for easy reading
        comparison_data = {
            "object_id": target_id,
            "source_text": source_text,
            "target_text": target_text,
            "iterations": args.iterations,
            "results": {}
        }
        
        # Build simplified results for all evaluated splits.
        dataset_names = [d for d in ("Train", "Test", "Eval") if d in initial_stats and d in final_stats]
        dataset_names += [
            d for d in final_stats.keys()
            if d in initial_stats and d not in dataset_names
        ]
        for ds_name in dataset_names:
            if ds_name not in initial_stats or ds_name not in final_stats:
                continue
            
            init_data = initial_stats[ds_name]
            final_data = final_stats[ds_name]
            total_views = final_data['valid_views']
            
            # Initialize result structure
            result = {
                "views": total_views,
                "clip_asr": {},
                "sam_iou": {},
                "quality": {}
            }
            
            # CLIP Attack Success Rate (ASR) - Only key metrics
            for m_name in eval_models:
                init_model = init_data['clip_models'][m_name]
                final_model = final_data['clip_models'][m_name]
                
                # Calculate UNTARGETED ASR percentages
                init_asr_top1 = (init_model['source_not_in_top1'] / total_views * 100) if total_views else 0.0
                final_asr_top1 = (final_model['source_not_in_top1'] / total_views * 100) if total_views else 0.0
                final_asr_top3 = (final_model['source_not_in_top3'] / total_views * 100) if total_views else 0.0
                
                result["clip_asr"][m_name] = {
                    "initial_top1_asr": round(init_asr_top1, 1),
                    "final_top1_asr": round(final_asr_top1, 1),
                    "final_top3_asr": round(final_asr_top3, 1),
                    "improvement": round(final_asr_top1 - init_asr_top1, 1)
                }
                
                # Calculate TARGETED ASR percentages (if target_text is provided)
                if target_text:
                    init_targeted_asr_top1 = (init_model.get('target_in_top1', 0) / total_views * 100) if total_views else 0.0
                    final_targeted_asr_top1 = (final_model.get('target_in_top1', 0) / total_views * 100) if total_views else 0.0
                    final_targeted_asr_top3 = (final_model.get('target_in_top3', 0) / total_views * 100) if total_views else 0.0
                    
                    result["clip_asr"][m_name]["targeted"] = {
                        "initial_top1_asr": round(init_targeted_asr_top1, 1),
                        "final_top1_asr": round(final_targeted_asr_top1, 1),
                        "final_top3_asr": round(final_targeted_asr_top3, 1),
                        "improvement": round(final_targeted_asr_top1 - init_targeted_asr_top1, 1)
                    }
            
            # Training-model confidence change (train split only).
            train_model = args.clip_model_name
            if train_model and 'source_conf_avg' in init_data and 'source_conf_avg' in final_data:
                init_src = init_data['source_conf_avg'].get(train_model, 0.0)
                final_src = final_data['source_conf_avg'].get(train_model, 0.0)
                init_tgt = init_data['target_conf_avg'].get(train_model, 0.0)
                final_tgt = final_data['target_conf_avg'].get(train_model, 0.0)
                result["confidence_change"] = {
                    "model": train_model,
                    "source": {"initial": round(init_src, 4), "final": round(final_src, 4), "delta": round(final_src - init_src, 4)},
                    "target": {"initial": round(init_tgt, 4), "final": round(final_tgt, 4), "delta": round(final_tgt - init_tgt, 4)},
                }
            
            # SAM IoU - Simpler format
            if 'sam_ious' in final_data and final_data['sam_ious']:
                for sam_name, final_iou in final_data['sam_ious'].items():
                    init_iou = init_data['sam_ious'].get(sam_name, 0.0)
                    result["sam_iou"][sam_name] = {
                        "initial": round(init_iou, 4),
                        "final": round(final_iou, 4),
                        "reduction": round(init_iou - final_iou, 4)  # Positive = IoU reduced (good for attack)
                    }
            
            # Visual Quality Metrics (PSNR, SSIM, LPIPS)
            if 'quality_metrics' in final_data and final_data['quality_metrics']:
                quality = final_data['quality_metrics']
                result["quality"] = {
                    "psnr": round(quality['psnr'], 2),
                    "ssim": round(quality['ssim'], 4),
                    "lpips": round(quality['lpips'], 4)
                }
            
            comparison_data["results"][ds_name] = result
        
        # Add to global list
        all_objects_comparison.append(comparison_data)
        
        json_output_path = os.path.join(args.output_dir, f"attack_comparison_id{target_id}.json")
        os.makedirs(args.output_dir, exist_ok=True)
        with open(json_output_path, 'w') as f:
            json.dump(comparison_data, f, indent=2)
        
        print(f"  [saved] {json_output_path}")
        
        # Save scene PLY and rendered views.
        object_output_dir = os.path.join(args.output_dir, f"object_{target_id:03d}_{source_text}")
        os.makedirs(object_output_dir, exist_ok=True)
        scene_ply_path = os.path.join(object_output_dir, f"scene_after_object{target_id}.ply")
        gaussians.save_ply(scene_ply_path)
        rendered_dir = os.path.join(object_output_dir, "rendered_views")
        os.makedirs(rendered_dir, exist_ok=True)
        
        # Render train views
        train_render_dir = os.path.join(rendered_dir, "train")
        os.makedirs(train_render_dir, exist_ok=True)
        
        render_count = 0
        with torch.no_grad():
            for idx, viewpoint_cam in enumerate(scene.getTrainCameras() if getattr(args, 'save_train_renders', True) else []):
                rendering = render(viewpoint_cam, gaussians, pipe, bg_white)["render"]
                save_image(rendering, os.path.join(train_render_dir, f"train_{idx:04d}.png"))
                render_count += 1
        
        print(f"  [scene] PLY and renders -> {object_output_dir}")
        swanlab_finish(args.use_swanlab)

    print(f"\n[done] Processed {len(all_objects_comparison)} objects")
    
    gaussians.save_ply(os.path.join(args.output_dir, "clip_attack_final.ply"))
    
    # Save global comparison summary
    if all_objects_comparison:
        summary_json_path = os.path.join(args.output_dir, "attack_comparison_all_objects.json")
        summary_data = {
            "total_objects": len(all_objects_comparison),
            "config": {
                "iterations": args.iterations,
                "semantic_model": args.semantic_model,
                "lambda_semantic": args.lambda_semantic,
                "lambda_sam": args.lambda_sam,
                "lambda_l1": args.lambda_l1,
                "lambda_ssim": args.lambda_ssim,
                "lambda_lpips": args.lambda_lpips,
                "lr": args.lr
            },
            "objects": all_objects_comparison
        }
        
        with open(summary_json_path, 'w') as f:
            json.dump(summary_data, f, indent=2)
        print(f"[saved] {len(all_objects_comparison)} objects: {summary_json_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--input_ply", type=str, required=True)
    parser.add_argument("--attack_config_path", type=str, required=True)
    # parser.add_argument("--gt_mask_dir", type=str, default=None,
    #                     help="Optional; Path to ground truth object masks for SAM prompt sampling.")
    parser.add_argument("--vocab_path", type=str, required=True)
    parser.add_argument("--source_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="results/clip_attack")
    parser.add_argument("--clip_model_name", type=str, default="ViT-H-14")
    parser.add_argument("--clip_model_path", type=str, default="models/open_clip_model.safetensors")
    
    # SigLIP Model (for training and evaluation)
    parser.add_argument("--siglip_path", type=str, default=None, help="Path to SigLIP model for training/evaluation (optional)")
    
    # SAM Training Model (for SAM loss)
    parser.add_argument("--sam_train_checkpoint", type=str, default="models/mobile_sam.pt", help="SAM checkpoint for training loss")
    parser.add_argument("--sam_train_type", type=str, default="vit_t", help="SAM model type for training (vit_b, vit_h, vit_t)")
    
    # SAM Checkpoints for Eval
    parser.add_argument("--sam_checkpoint", type=str, default="models/sam_vit_b_01ec64.pth")
    parser.add_argument("--sam_vit_h_checkpoint", type=str, default="models/sam_vit_h_4b8939.pth")
    parser.add_argument("--mobile_sam_checkpoint", type=str, default="models/mobile_sam.pt")

    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--save_every", type=int, default=200)
    parser.add_argument("--semantic_model", type=str, default="clip", choices=["clip", "siglip"],
                        help="Choose semantic model for training loss: 'clip' uses --clip_model_name; 'siglip' uses --siglip_path")
    parser.add_argument("--semantic_objective", type=str, default="push_source",
                        choices=[None, "target", "push_source", "both"],
                        help="Semantic objective: target (maximize p(target)), push_source (minimize p(source)), both (weighted sum). "
                             "If not set, uses legacy --pull_weight behavior.")
    parser.add_argument("--semantic_target_weight", type=float, default=1.0,
                        help="Weight for target objective when --semantic_objective=both")
    parser.add_argument("--semantic_push_weight", type=float, default=1.0,
                        help="Weight for push_source objective when --semantic_objective=both")
    parser.add_argument("--lambda_semantic", type=float, default=3.0, help="Weight for semantic loss (CLIP or SigLIP)")
    parser.add_argument("--loss_temperature", type=float, default=0.07,
                        help="Temperature for CE logits: logits / temperature (smaller = sharper).")
    parser.add_argument("--pull_weight", type=float, default=0.0,
                        help="When > 0, targeted attack (pull toward target); when 0, untargeted only.")
    parser.add_argument("--lambda_sam", type=float, default=20.0, help="Weight for SAM loss (set to 0 to disable SAM attack)")
    parser.add_argument("--sam_render_in_scene", type=str2bool, default=True,
                        help="When True, render object in full scene for SAM loss/eval; when False, render object only")
    parser.add_argument("--sam_select_by_gt", type=str2bool, default=False,
                        help="When True, select the SAM multimask branch with highest IoU to the rendered object alpha mask")
    parser.add_argument("--sam_loss_strategy", type=str, default="minimize", choices=["minimize", "invert", "suppress"],
                        help="SAM logits loss strategy: 'minimize' (push to uncertainty), 'invert' (flip predictions), 'suppress' (suppress foreground)")
    parser.add_argument("--sam_logits_weight", type=float, default=0.0,
                        help="Weight for the direct SAM logits-suppression term (over the clean object region), added on top of the Dice loss. 0.0 keeps the original Dice-only behavior.")
    parser.add_argument("--lambda_l1", type=float, default=2.0)
    parser.add_argument("--lambda_ssim", type=float, default=2.0)
    parser.add_argument("--lambda_lpips", type=float, default=3.0)
    parser.add_argument("--top_k_ratio", type=float, default=0.3,
                        help="Each iteration sample one view from the top K%% worst views by loss (0.0-1.0).")

    parser.add_argument("--random_background", type=str2bool, default=True,
                        help="Enable random background colors for semantic crop (vs fixed white)")
    parser.add_argument("--random_bg_prob", type=float, default=0.5,
                        help="Probability of using random background (0.0-1.0)")
    parser.add_argument("--random_bg_brightness", type=float, default=1.5,
                        help="Brightness multiplier for random background (1.0=normal, >1.0=brighter)")

    # Train-time Novel View Augmentation (perturb train cameras)
    parser.add_argument("--enable_train_novel_views", type=str2bool, default=False,
                        help="Augment training with perturbed novel views")
    parser.add_argument("--train_novel_num_perturbations", type=int, default=1,
                        help="Number of perturbations per train view")
    parser.add_argument("--train_novel_translation_std", type=float, default=0.0,
                        help="Std for train camera translation perturbation (0=no translation)")
    parser.add_argument("--train_novel_rotation_std", type=float, default=0.01,
                        help="Std for train camera rotation perturbation (radians)")
    
    parser.add_argument("--eval_perturb_std", type=float, default=0.05,
                        help="Perturbation std for reconstructing eval set (must match generate_eval_dataset.py)")
    
    parser.add_argument("--use_swanlab", type=str2bool, default=False)
    parser.add_argument("--swanlab_minimal", type=str2bool, default=True,
                        help="If True, only log scalar metrics when external logging is enabled.")
    parser.add_argument("--swanlab_project", type=str, default="LOST")
    parser.add_argument("--swanlab_run_name", type=str, default="clip_attack")
    parser.add_argument("--max_objects", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=0,
                        help="Seed for Python / NumPy / PyTorch (paper: 0); negative disables seeding.")
    parser.add_argument("--save_train_renders", type=str2bool, default=True)
    parser.add_argument("--share_source_clip", type=str2bool, default=False)
    parser.add_argument("--only_ids", type=str, default="")
    run_clip_attack(parser.parse_args())
