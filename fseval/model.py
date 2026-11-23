"""Load the released FoundationStereo checkpoints and run inference at native resolution.

The preprocessing mirrors the official scripts/run_demo.py: RGB 0-255 input, optional
resize by `scale` (cv2 bilinear), padding to a multiple of 32, mixed precision, and
either a single forward pass or the hierarchical (coarse-to-fine) mode. Predictions made
on a downscaled input are upsampled back to the native resolution and their disparity
values are multiplied by the width ratio, so metrics are always computed at native size.
"""
import os
import sys

import cv2
import torch
import torch.nn.functional as F


def load_model(fs_repo, ckpt_path, device="cuda"):
    """Return (model, cfg) for a checkpoint folder holding model_best_bp2.pth + cfg.yaml."""
    if fs_repo not in sys.path:
        sys.path.insert(0, fs_repo)
    from omegaconf import OmegaConf
    from core.foundation_stereo import FoundationStereo

    cfg = OmegaConf.load(os.path.join(os.path.dirname(ckpt_path), "cfg.yaml"))
    if "vit_size" not in cfg:
        cfg["vit_size"] = "vitl"  # same default as the official demo
    model = FoundationStereo(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg


@torch.no_grad()
def predict_disparity(model, left, right, scale=1.0, hiera=False, iters=32, device="cuda"):
    """Predict left-view disparity (HxW float32 tensor on `device`) at the input's native size.

    left, right: HxWx3 uint8 RGB numpy arrays.
    """
    from core.utils.utils import InputPadder  # available once load_model() set sys.path

    height, width = left.shape[:2]
    if scale != 1.0:
        if not 0 < scale < 1:
            raise ValueError("scale must be in (0, 1]")
        left = cv2.resize(left, None, fx=scale, fy=scale)
        right = cv2.resize(right, None, fx=scale, fy=scale)

    to_tensor = lambda img: torch.as_tensor(img, device=device).float()[None].permute(0, 3, 1, 2)
    img0, img1 = to_tensor(left), to_tensor(right)
    padder = InputPadder(img0.shape, divis_by=32, force_square=False)
    img0, img1 = padder.pad(img0, img1)

    with torch.autocast("cuda", enabled=True):
        if hiera:
            disp = model.run_hierachical(img0, img1, iters=iters, test_mode=True, small_ratio=0.5)
        else:
            disp = model.forward(img0, img1, iters=iters, test_mode=True)
    disp = padder.unpad(disp.float())  # (1, 1, h, w)

    if disp.shape[-2:] != (height, width):
        ratio = width / disp.shape[-1]
        disp = F.interpolate(disp, size=(height, width), mode="bilinear", align_corners=False) * ratio
    return disp[0, 0]
