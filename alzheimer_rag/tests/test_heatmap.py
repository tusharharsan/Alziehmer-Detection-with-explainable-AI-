"""
tests/test_heatmap.py
Unit test: heatmap pipeline produces a valid PNG from a dummy tensor.
"""

import sys
import tempfile
from pathlib import Path
import numpy as np
import torch
import cv2
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from alzheimer_rag.pipelines.heatmap_pipeline import tensor_to_heatmap


def test_heatmap_created():
    """Given a dummy (1,64,28,28) feature tensor, a PNG should be saved."""
    dummy_tensor = torch.randn(1, 64, 28, 28)
    dummy_mri = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)
        save_path = tensor_to_heatmap(
            tensor=dummy_tensor,
            original_mri_np=dummy_mri,
            layer_name="test_layer",
            patient_id="test_patient",
            output_dir=output_dir,
            alpha=0.5,
        )
        assert save_path.exists(), f"Heatmap PNG not found at {save_path}"
        img = cv2.imread(str(save_path))
        assert img is not None, "Saved PNG could not be read by cv2"
        assert img.shape[:2] == (224, 224), f"Expected 224x224, got {img.shape}"
        print(f"  Heatmap saved: {save_path.name}  shape={img.shape}")


def test_heatmap_constant_tensor():
    """A constant tensor should not crash (zero variance case)."""
    dummy_tensor = torch.ones(1, 32, 14, 14)
    dummy_mri = np.zeros((128, 128, 3), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = tensor_to_heatmap(
            tensor=dummy_tensor,
            original_mri_np=dummy_mri,
            layer_name="const",
            patient_id="p0",
            output_dir=Path(tmpdir),
        )
        assert save_path.exists()
