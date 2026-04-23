"""
pipelines/heatmap_pipeline.py  —  Pipeline A
Converts a (B, C, H, W) feature tensor into a coloured heatmap
blended over the original MRI image and saves it as a PNG.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def tensor_to_heatmap(
    tensor: torch.Tensor,
    original_mri_np: np.ndarray,
    layer_name: str,
    patient_id: str,
    output_dir: Path,
    alpha: float = 0.5,
) -> Path:
    """
    Convert a single batch element's feature map to a colour heatmap.

    Parameters
    ----------
    tensor : torch.Tensor  shape (B, C, H, W)
        Feature tensor captured by the forward hook.
    original_mri_np : np.ndarray  shape (H_orig, W_orig, 3)  uint8 BGR
        The original MRI image (as loaded by cv2.imread).
    layer_name : str
        Used in the filename, e.g. "layer_12".
    patient_id : str
        Used in the filename.
    output_dir : Path
        Directory to save the PNG.
    alpha : float
        Blend weight for the heatmap overlay (0 = original, 1 = heatmap).

    Returns
    -------
    save_path : Path
        Absolute path of the saved PNG.
    """
    # ── 1. Take only the first batch element ──────────────────────────
    feat = tensor[0]          # (C, H, W)

    # ── 2. Channel-average → 2D spatial activation map ────────────────
    cam_2d = feat.mean(dim=0)  # (H, W)

    # ── 3. Min-max normalise to [0, 1] ────────────────────────────────
    cam_min = cam_2d.min()
    cam_max = cam_2d.max()
    if (cam_max - cam_min).item() < 1e-8:
        cam_2d = torch.zeros_like(cam_2d)
    else:
        cam_2d = (cam_2d - cam_min) / (cam_max - cam_min)

    # ── 4. Upsample to original MRI size (bicubic for sharper edges) ──
    h_orig, w_orig = original_mri_np.shape[:2]
    cam_4d = cam_2d.unsqueeze(0).unsqueeze(0)   # (1, 1, H, W)
    cam_up = F.interpolate(
        cam_4d,
        size=(h_orig, w_orig),
        mode="bicubic",          # sharper than bilinear — preserves tissue edges
        align_corners=False,
    )
    cam_np = cam_up.squeeze().cpu().numpy()       # (H_orig, W_orig) float32 ~[0,1]

    # ── 4b. Guided sharpening: multiply by Laplacian edge map of original ─
    # Makes heat concentrations align tightly with actual tissue boundaries.
    mri_uint8 = (original_mri_np * 255).astype(np.uint8) if original_mri_np.dtype != np.uint8 else original_mri_np
    mri_gray = cv2.cvtColor(mri_uint8, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    lap = np.abs(cv2.Laplacian(mri_gray, cv2.CV_32F, ksize=3))
    lap_norm = lap / (lap.max() + 1e-8)
    # Blend: 70% base activation + 30% edge-guided sharpening
    cam_np = 0.70 * cam_np + 0.30 * cam_np * (1.0 + lap_norm)
    cam_np = np.clip(cam_np, 0.0, 1.0)

    # ── 5. Convert to uint8 and apply JET colourmap ───────────────────
    cam_uint8 = (cam_np * 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)

    # ── 6. Ensure original MRI is BGR uint8 ───────────────────────────
    if original_mri_np.dtype != np.uint8:
        mri_bgr = (original_mri_np * 255).astype(np.uint8)
    else:
        mri_bgr = original_mri_np.copy()

    if mri_bgr.ndim == 2:          # grayscale → BGR
        mri_bgr = cv2.cvtColor(mri_bgr, cv2.COLOR_GRAY2BGR)

    # ── 7. Blend ───────────────────────────────────────────────────────
    blended = cv2.addWeighted(mri_bgr, 1 - alpha, heatmap_bgr, alpha, 0)

    # ── 8. Save ────────────────────────────────────────────────────────
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / f"{patient_id}_{layer_name}_heatmap.png"
    cv2.imwrite(str(save_path), blended)

    return save_path
