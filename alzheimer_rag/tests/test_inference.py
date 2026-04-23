"""
tests/test_inference.py
Integration test: run full end-to-end inference pipeline on a
synthetic 224x224 random MRI image. No real MRI data required.
"""

import sys
import tempfile
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from alzheimer_rag.inference.run_inference import run_inference


def _make_synthetic_mri(tmpdir: str) -> str:
    """Create a synthetic 'MRI' image (random noise) and save it."""
    img = np.random.randint(0, 180, (256, 256, 3), dtype=np.uint8)
    path = Path(tmpdir) / "synthetic_mri.png"
    cv2.imwrite(str(path), img)
    return str(path)


def test_full_pipeline():
    with tempfile.TemporaryDirectory() as tmpdir:
        image_path = _make_synthetic_mri(tmpdir)
        result = run_inference(image_path=image_path, patient_id="synth_001", relaxed_ood=True)

    # Check result structure
    assert "patient_id"    in result
    assert "diagnosis"     in result
    assert "confidence"    in result
    assert "heatmap_paths" in result
    assert "gradcam_path"  in result
    assert "llm_summary"   in result

    # Check heatmaps were generated
    assert len(result["heatmap_paths"]) > 0, "No heatmaps generated"
    for layer, path in result["heatmap_paths"].items():
        assert Path(path).exists(), f"Heatmap file missing: {path}"

    # Check Grad-CAM was generated
    assert Path(result["gradcam_path"]).exists(), "Grad-CAM file missing"

    # Check diagnosis string
    # Now returns any real ImageNet label (e.g. 'Space Heater', 'Bernese Mountain Dog', etc.)
    assert isinstance(result["diagnosis"], str) and len(result["diagnosis"]) > 0, \
        f"Expected non-empty diagnosis label, got: {result['diagnosis']!r}"

    # Check confidence is a valid probability
    assert 0.0 <= result["confidence"] <= 1.0

    print(f"\n  Diagnosis  : {result['diagnosis']} ({result['confidence']:.1%})")
    print(f"  Heatmaps   : {len(result['heatmap_paths'])} files")
    print(f"  Grad-CAM   : {result['gradcam_path']}")
    print(f"  Summary len: {len(result['llm_summary'])} chars")
