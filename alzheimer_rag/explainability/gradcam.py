"""
explainability/gradcam.py
Grad-CAM implementation targeting the last dense block of DenseNet201.
Produces a heatmap showing which image regions drove the final prediction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM).

    Targets DenseNet201's final dense block (`model.features.denseblock4`)
    by default. Can be pointed at any nn.Module.
    """

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        self.model = model
        self.target_layer = target_layer or model.features.denseblock4

        self._gradients: Optional[torch.Tensor] = None
        self._activations: Optional[torch.Tensor] = None
        self._fwd_handle = None
        self._bwd_handle = None

    # ------------------------------------------------------------------
    def _register_hooks(self) -> None:
        def fwd_hook(module, input, output):
            self._activations = output.detach()

        def bwd_hook(module, grad_input, grad_output):
            self._gradients = grad_output[0].detach()

        self._fwd_handle = self.target_layer.register_forward_hook(fwd_hook)
        self._bwd_handle = self.target_layer.register_full_backward_hook(bwd_hook)

    def _remove_hooks(self) -> None:
        if self._fwd_handle:
            self._fwd_handle.remove()
        if self._bwd_handle:
            self._bwd_handle.remove()

    # ------------------------------------------------------------------
    def generate(
        self,
        input_tensor: torch.Tensor,
        original_mri_np: np.ndarray,
        patient_id: str,
        output_dir: Path,
        class_idx: Optional[int] = None,
        alpha: float = 0.5,
    ) -> tuple[Path, float, int]:
        """
        Run a forward+backward pass and generate the Grad-CAM heatmap.

        Parameters
        ----------
        input_tensor : torch.Tensor  shape (1, 3, H, W)
        original_mri_np : np.ndarray  shape (H_orig, W_orig, 3) uint8 BGR
        patient_id : str
        output_dir : Path
        class_idx : int or None
            Class index to generate CAM for.  If None, uses the
            argmax of the model output (i.e. the predicted class).
        alpha : float
            Heatmap blend weight.

        Returns
        -------
        save_path : Path
        confidence : float   (softmax probability of predicted class)
        pred_class : int     (0 = Cognitively Normal, 1 = Alzheimer's or ImageNet class)
        """
        self.model.eval()
        self._register_hooks()

        try:
            # Forward pass — keep gradient computation for Grad-CAM
            input_tensor.requires_grad_(False)
            with torch.set_grad_enabled(True):
                inp = input_tensor.clone().requires_grad_(True)
                output = self.model(inp)              # (1, num_classes)

            probs = torch.softmax(output, dim=1)
            if class_idx is None:
                class_idx = int(output.argmax(dim=1).item())

            confidence = float(probs[0, class_idx].item())

            # Backward pass
            self.model.zero_grad()
            score = output[0, class_idx]
            score.backward()

            # ── Compute Grad-CAM ──────────────────────────────────────
            grads = self._gradients        # (1, C, h, w) or (C, h, w)
            acts  = self._activations      # (1, C, h, w)

            if grads is None or acts is None:
                raise RuntimeError("Grad-CAM hooks did not fire — check target layer.")

            # Ensure batch dim is present
            if grads.dim() == 3:
                grads = grads.unsqueeze(0)
            if acts.dim() == 3:
                acts = acts.unsqueeze(0)

            # Global-average the gradients over spatial dims → weights
            weights = grads.mean(dim=(2, 3), keepdim=True)   # (1, C, 1, 1)
            cam = (weights * acts).sum(dim=1, keepdim=True)  # (1, 1, h, w)
            cam = F.relu(cam)

            # Normalise
            cam_min = cam.min()
            cam_max = cam.max()
            if (cam_max - cam_min).item() > 1e-8:
                cam = (cam - cam_min) / (cam_max - cam_min)

            # Upsample to original image size
            h_orig, w_orig = original_mri_np.shape[:2]
            cam_up = F.interpolate(cam, size=(h_orig, w_orig), mode="bilinear", align_corners=False)
            cam_np = cam_up.squeeze().cpu().numpy()          # (H_orig, W_orig)

            # Colourmap + blend
            cam_uint8 = (cam_np * 255).astype(np.uint8)
            heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)

            if original_mri_np.dtype != np.uint8:
                mri_bgr = (original_mri_np * 255).astype(np.uint8)
            else:
                mri_bgr = original_mri_np.copy()
            if mri_bgr.ndim == 2:
                mri_bgr = cv2.cvtColor(mri_bgr, cv2.COLOR_GRAY2BGR)

            blended = cv2.addWeighted(mri_bgr, 1 - alpha, heatmap_bgr, alpha, 0)

            output_dir.mkdir(parents=True, exist_ok=True)
            save_path = output_dir / f"{patient_id}_gradcam_final.png"
            cv2.imwrite(str(save_path), blended)

        finally:
            self._remove_hooks()

        return save_path, confidence, class_idx
