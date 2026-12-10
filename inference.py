"""
Standalone CPU inference module for Industrial Surface Defect Segmentation.
Matches the exact preprocessing, architectures, 4-view TTA, ensemble blending,
threshold/min-area rules, and column-major RLE codec from final notebook.ipynb.
"""

import os
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]
IMG_H = 128
IMG_W = 800

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

ENSEMBLE_SPECS = [
    ("unet_resnet34_pretrained", "unet_resnet34_pretrained_best.pth", 0.25),
    ("deeplabv3_resnet50", "deeplabv3_resnet50_best.pth", 0.75),
]

DEFAULT_SETTINGS = {
    "defect_a": (0.20, 200),
    "defect_b": (0.20, 400),
    "defect_c": (0.25, 200),
    "defect_d": (0.45, 200),
}

DEFECT_COLORS = {
    "defect_a": (46, 204, 113),   # Green
    "defect_b": (52, 152, 219),   # Blue
    "defect_c": (231, 76, 60),    # Red
    "defect_d": (241, 196, 15),   # Yellow
}

DEFECT_HEX = {
    "defect_a": "#2ECC71",
    "defect_b": "#3498DB",
    "defect_c": "#E74C3C",
    "defect_d": "#F1C40F",
}


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class ResNetUNet(nn.Module):
    def __init__(self, out_ch=4, pretrained=False):
        super().__init__()
        weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = torchvision.models.resnet34(weights=weights)
        self.pretrained_loaded = bool(pretrained)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.pool = backbone.maxpool
        self.layer1, self.layer2 = backbone.layer1, backbone.layer2
        self.layer3, self.layer4 = backbone.layer3, backbone.layer4

        self.dec4 = DecoderBlock(512, 256, 256)
        self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128, 64, 64)
        self.dec1 = DecoderBlock(64, 64, 32)
        self.head = nn.Conv2d(32, out_ch, 1)

    def forward(self, x):
        size = x.shape[2:]
        s0 = self.stem(x)
        s1 = self.layer1(self.pool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.layer4(s3)
        d = self.dec4(s4, s3)
        d = self.dec3(d, s2)
        d = self.dec2(d, s1)
        d = self.dec1(d, s0)
        d = F.interpolate(d, size=size, mode="bilinear", align_corners=False)
        return self.head(d)


class DeepLabModel(nn.Module):
    def __init__(self, out_ch=4, pretrained=False):
        super().__init__()
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = torchvision.models.segmentation.deeplabv3_resnet50(
            weights=None, weights_backbone=weights, num_classes=out_ch, aux_loss=False
        )
        self.pretrained_loaded = bool(pretrained)

    def forward(self, x):
        return self.net(x)["out"]


def build_model(name, pretrained=False):
    if name == "unet_resnet34_pretrained":
        return ResNetUNet(pretrained=pretrained)
    if name == "deeplabv3_resnet50":
        return DeepLabModel(pretrained=pretrained)
    raise ValueError(f"Unsupported deployment model: {name}")


def rle_decode(rle_string, height=IMG_H, width=IMG_W):
    """Decode column-major 1-based RLE string into a binary (height, width) uint8 array."""
    mask = np.zeros(height * width, dtype=np.uint8)
    if isinstance(rle_string, str) and rle_string.strip() != "":
        numbers = np.array(rle_string.split(), dtype=np.int64)
        starts = numbers[0::2] - 1
        lengths = numbers[1::2]
        for start, length in zip(starts, lengths):
            mask[start:start + length] = 1
    return mask.reshape((width, height)).T


def rle_encode(mask):
    """Encode a binary (height, width) mask into a column-major RLE string."""
    pixels = mask.T.flatten().astype(np.uint8)
    pixels = np.concatenate([[0], pixels, [0]])
    changes = np.where(pixels[1:] != pixels[:-1])[0] + 1
    changes[1::2] -= changes[0::2]
    return " ".join(str(x) for x in changes)


def _get_secret(key):
    val = os.environ.get(key)
    if val:
        return val
    try:
        import streamlit as st
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return None


def resolve_checkpoint(filename, models_dir=None, hf_repo=None):
    """Resolve checkpoint from deploy/models/ locally, else download from HF_WEIGHTS_REPO."""
    if models_dir is None:
        models_dir = Path(__file__).resolve().parent / "models"
    local_path = Path(models_dir) / filename
    if local_path.is_file():
        return str(local_path)

    repo_id = hf_repo or _get_secret("HF_WEIGHTS_REPO")
    if not repo_id:
        raise RuntimeError(
            f"Checkpoint '{filename}' not found in '{local_path}' and HF_WEIGHTS_REPO is not set. "
            "Set HF_WEIGHTS_REPO in Streamlit Secrets or place the .pth files inside deploy/models/."
        )

    from huggingface_hub import hf_hub_download

    token = _get_secret("HF_TOKEN")
    downloaded = hf_hub_download(repo_id=repo_id, filename=filename, token=token)
    return downloaded


def load_ensemble_models(models_dir=None, hf_repo=None):
    """Load the ensemble models on CPU in eval mode."""
    loaded = []
    for model_name, filename, weight in ENSEMBLE_SPECS:
        ckpt_path = resolve_checkpoint(filename, models_dir=models_dir, hf_repo=hf_repo)
        model = build_model(model_name, pretrained=False)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval()
        loaded.append((model_name, model, float(weight)))
    return loaded


def preprocess_pil_image(pil_img):
    """
    Convert image to RGB, resize to (800, 128) only if dimensions differ,
    scale to [0, 1], and apply ImageNet normalization.
    """
    rgb = pil_img.convert("RGB")
    orig_size = rgb.size
    was_resized = orig_size != (IMG_W, IMG_H)
    if was_resized:
        rgb = rgb.resize((IMG_W, IMG_H), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr.copy()).permute(2, 0, 1)
    tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
    return tensor, rgb, was_resized, orig_size


@torch.inference_mode()
def batch_probabilities(model, imgs, tta=True):
    """Exact 4-view flip TTA from final notebook.ipynb."""
    dimensions = [(), (3,), (2,), (2, 3)] if tta else [()]
    total = None
    for dims in dimensions:
        view = imgs.flip(dims) if dims else imgs
        prob = model(view).float().sigmoid()
        if dims:
            prob = prob.flip(dims)
        total = prob if total is None else total + prob
    return total / len(dimensions)


@torch.inference_mode()
def predict_ensemble_batch(loaded_models, batch_tensor, tta=True):
    """Compute weighted ensemble probability tensor of shape (B, 4, 128, 800)."""
    total_weight = sum(w for _, _, w in loaded_models)
    blended = None
    for _, model, weight in loaded_models:
        probs = batch_probabilities(model, batch_tensor, tta=tta)
        scaled = probs * (weight / total_weight)
        blended = scaled if blended is None else blended + scaled
    return blended.cpu().numpy()


def postprocess_probs(probs_4hw, settings=None):
    """
    Apply per-class probability threshold and total-area rule from Cell 32:
      mask = prob > threshold
      keep mask iff mask.sum() >= max(min_area, 1)
    """
    if settings is None:
        settings = DEFAULT_SETTINGS
    masks = {}
    for c, defect in enumerate(DEFECTS):
        threshold, min_area = settings[defect]
        mask = probs_4hw[c] > float(threshold)
        if int(mask.sum()) >= max(int(min_area), 1):
            masks[defect] = mask.astype(np.uint8)
        else:
            masks[defect] = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    return masks


def render_overlay(pil_img, masks_dict, opacity=0.55):
    """Alpha-blend defect masks onto an RGB PIL image."""
    rgb = pil_img.convert("RGB")
    if rgb.size != (IMG_W, IMG_H):
        rgb = rgb.resize((IMG_W, IMG_H), Image.Resampling.BILINEAR)
    base = np.asarray(rgb, dtype=np.float32)
    out = base.copy()
    alpha = float(opacity)

    for defect in DEFECTS:
        mask = masks_dict.get(defect)
        if mask is not None and mask.any():
            color = np.asarray(DEFECT_COLORS[defect], dtype=np.float32)
            sel = mask > 0
            out[sel] = out[sel] * (1.0 - alpha) + color * alpha

    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def masks_to_rle_dict(masks_dict, empty_token=" "):
    """Encode a dict of binary masks into RLE strings (single space if empty)."""
    out = {}
    for defect in DEFECTS:
        mask = masks_dict[defect]
        out[defect] = rle_encode(mask) if mask.any() else empty_token
    return out
