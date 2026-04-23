"""
pipelines/vector_pipeline.py
Pipeline B: Convert a captured feature tensor into a Spatial Pyramid Pooling (SPP)
1D vector with L2-normalisation and metadata, then suitable for Qdrant storage.

WHY SPP OVER GAP:
  Global Average Pooling collapses a (C, H, W) tensor to a (C,) vector by averaging
  *all* spatial positions together. This destroys positional information — if Alzheimer's
  damage is localised in the top-left quadrant of the brain, GAP washes that signal out.

  Spatial Pyramid Pooling instead applies average-pooling at multiple spatial scales:
    Level 0: 1×1   -> C values  (global context — same as GAP)
    Level 1: 2×2   -> C×4 values  (quadrant-level spatial info)
    Level 2: 3×3   -> C×9 values  (finer 9-region grid)

  All levels are concatenated → a vector of size C × (1 + 4 + 9) = C × 14.
  This gives the RAG system rich region-level matching instead of pure global similarity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F


def _spp_pool(feature: torch.Tensor, levels: tuple[int, ...] = (1, 2, 3)) -> torch.Tensor:
    """
    Apply Spatial Pyramid Pooling and return a concatenated 1D float32 tensor.

    Args:
        feature: (C, H, W)  — already on CPU, no batch dimension.
        levels:  tuple of pool grid sizes (1 means 1×1 = global, 2 means 2×2, etc.)

    Returns:
        (C * sum(l²),) float32 tensor.
    """
    parts = []
    for lvl in levels:
        # F.adaptive_avg_pool2d wants (B, C, H, W) — add/remove batch dim
        pooled = F.adaptive_avg_pool2d(feature.unsqueeze(0), output_size=(lvl, lvl))
        # pooled: (1, C, lvl, lvl) → flatten spatial → (1, C*lvl*lvl)
        parts.append(pooled.view(1, -1))  # (1, C*lvl²)
    return torch.cat(parts, dim=1).squeeze(0)   # (C * sum(lvl²),)


def tensor_to_vector(
    tensor: torch.Tensor,
    layer_name: str,
    patient_id: str,
    diagnosis: str,
    heatmap_path: str,
    spp_levels: tuple[int, ...] = (1, 2, 3),
) -> Dict[str, Any]:
    """
    Convert a hooked layer tensor to an SPP 1D vector with metadata.

    Args:
        tensor:       (1, C, H, W) float32 tensor from the hook.
        layer_name:   Layer identifier string, e.g. "layer_12".
        patient_id:   Patient / session identifier.
        diagnosis:    Preliminary diagnosis label.
        heatmap_path: Path to the saved heatmap image for this layer.
        spp_levels:   Pyramid levels for SPP pooling.

    Returns:
        Dict with keys: "vector" (np.ndarray, L2-normalised),
                        "metadata" (dict), "dimension" (int).
    """
    # Remove batch dim → (C, H, W), move to CPU float32
    feature = tensor.squeeze(0).detach().cpu().float()

    # SPP pooling → (C * sum(lvl²),)
    vec = _spp_pool(feature, levels=spp_levels)

    # L2-normalise for cosine similarity in Qdrant
    norm = vec.norm()
    if norm > 1e-8:
        vec = vec / norm

    vec_np = vec.numpy().astype(np.float32)

    metadata: Dict[str, Any] = {
        "patient_id":   patient_id,
        "layer_name":   layer_name,
        "diagnosis":    diagnosis,
        "heatmap_path": heatmap_path,
        "vector_dim":   int(vec_np.shape[0]),
        "spp_levels":   list(spp_levels),
    }

    return {
        "vector":    vec_np,
        "metadata":  metadata,
        "dimension": int(vec_np.shape[0]),
    }
