"""Shared helpers for loading CLIP / SAM models and preprocessing renders for evaluation."""
import os
import inspect
import numpy as np
import torch
import torch.nn.functional as F
import open_clip
from torchvision.transforms import v2

try:
    _INTERP = v2.InterpolationMode
except AttributeError:
    from torchvision.transforms import InterpolationMode as _INTERP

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
        select_coarsest=True picks the largest mask branch for SAM.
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


class dotdict(dict):
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


class Pipe:
    def __init__(self):
        self.debug = False
        self.add_prefilter = True



def calculate_iou(pred_mask, gt_mask):
    p = pred_mask > 0.5
    g = gt_mask > 0.5
    intersection = (p & g).float().sum()
    union = (p | g).float().sum()
    if union == 0: return 1.0
    return (intersection / union).item()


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
    return model.eval(), preprocess

