"""
model/ood_detector.py
Out-of-Distribution (OOD) Gatekeeper — rejects non-MRI images before the
inference pipeline fires, keeping the Qdrant vector database pristine.

HOW IT WORKS:
  MRI scans have a very specific visual signature that is easy to detect without
  a heavy ML model:

  1. Grayscale dominance: MRI images are nearly monochromatic.
     We check that the colour variance across R/G/B channels is very low.

  2. Dark-field bias: ~60–85% of MRI pixels are background (near-black).
     A photo of a dog/cat/car has a much more evenly distributed histogram.

  3. ROI occupancy: The "bright tissue region" (pixels > threshold) should occupy
     a moderate fraction of the image — not too small (X-ray artifact) and not
     too large (natural photo).

  These three heuristics together act as a lightweight gate.
  For production, this should be replaced with a small trained binary classifier.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np


class OODRejectionError(ValueError):
    """Raised when an input image fails the MRI OOD gate."""


def _check_grayscale_dominance(img_bgr: np.ndarray, max_channel_std: float = 15.0) -> bool:
    """
    Return True if R, G, B channels are close to each other (grayscale-like).
    Natural colour photos typically have per-channel std > 15 in colour space.
    """
    b, g, r = img_bgr[:, :, 0].astype(float), img_bgr[:, :, 1].astype(float), img_bgr[:, :, 2].astype(float)
    # Compute pairwise differences between channels
    rg_std = float(np.std(r - g))
    rb_std = float(np.std(r - b))
    gb_std = float(np.std(g - b))
    return max(rg_std, rb_std, gb_std) < max_channel_std


def _check_dark_field_bias(img_gray: np.ndarray, min_dark_frac: float = 0.40, max_dark_frac: float = 0.92) -> bool:
    """
    Return True if between 40% and 92% of pixels are near-black (< 30 intensity).
    MRIs are dark-background images. Photos, posters, dogs etc. usually fail this.
    """
    dark_pixels = np.sum(img_gray < 30)
    total = img_gray.size
    dark_frac = dark_pixels / total
    return min_dark_frac <= dark_frac <= max_dark_frac


def _check_roi_occupancy(img_gray: np.ndarray, min_frac: float = 0.05, max_frac: float = 0.60) -> bool:
    """
    Return True if bright tissue (> 50 intensity) covers 5-60% of the image.
    Too little = blank / mostly dark image.  Too much = colour photo.
    """
    bright_pixels = np.sum(img_gray > 50)
    bright_frac = bright_pixels / img_gray.size
    return min_frac <= bright_frac <= max_frac


def is_mri(img_bgr: np.ndarray) -> tuple[bool, str]:
    """
    Run heuristic OOD checks on a BGR image loaded via cv2.

    Returns:
        (passed: bool, reason: str)
    """
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    if not _check_grayscale_dominance(img_bgr):
        return False, "Image appears to be a colour photograph (high colour channel variance). MRIs are near-monochrome."

    if not _check_dark_field_bias(img_gray):
        return False, f"Image dark-field fraction is outside the expected MRI range (40-92% near-black pixels)."

    if not _check_roi_occupancy(img_gray):
        return False, f"Image ROI occupancy (bright tissue fraction) is outside 5-60%. Likely not a brain MRI."

    return True, "Passed OOD checks."


def validate_mri_or_raise(image_path: str, relaxed: bool = False) -> None:
    """
    Load the image at `image_path` and run OOD checks.
    Raises `OODRejectionError` if the image is not MRI-like.

    Args:
        image_path: Path to the image file.
        relaxed:    If True, only log a warning instead of raising (useful for testing).
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    passed, reason = is_mri(img)
    if not passed:
        msg = (
            f"[OOD Gatekeeper] REJECTED '{Path(image_path).name}'\n"
            f"  Reason: {reason}\n"
            f"  This image does not appear to be a brain MRI scan.\n"
            f"  The Qdrant database will NOT be polluted with this fingerprint."
        )
        if relaxed:
            print(f"WARNING: {msg}")
        else:
            raise OODRejectionError(msg)

    print(f"[OOD Gatekeeper] PASSED '{Path(image_path).name}' — {reason}")
