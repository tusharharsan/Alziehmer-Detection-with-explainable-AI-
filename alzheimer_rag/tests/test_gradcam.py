"""
tests/test_gradcam.py
Unit test: Grad-CAM produces a valid PNG from a dummy input.
"""

import sys
import tempfile
from pathlib import Path
import numpy as np
import torch
import cv2

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from alzheimer_rag.model.densenet_model import load_densenet201
from alzheimer_rag.explainability.gradcam import GradCAM


def test_gradcam_produces_image():
    device = torch.device("cpu")
    model, _ = load_densenet201(device)

    dummy_input = torch.randn(1, 3, 224, 224)
    dummy_mri   = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

    with tempfile.TemporaryDirectory() as tmpdir:
        gradcam = GradCAM(model=model)
        save_path, confidence, pred_class = gradcam.generate(
            input_tensor=dummy_input,
            original_mri_np=dummy_mri,
            patient_id="test_patient",
            output_dir=Path(tmpdir),
        )

        assert save_path.exists(), f"Grad-CAM PNG not found at {save_path}"
        img = cv2.imread(str(save_path))
        assert img is not None
        assert img.shape[:2] == (224, 224)
        assert 0.0 <= confidence <= 1.0
        print(f"  Grad-CAM saved: {save_path.name}  confidence={confidence:.3f}  class={pred_class}")
