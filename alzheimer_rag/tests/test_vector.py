"""
tests/test_vector.py
Unit test: SPP vector pipeline returns correct shape and normalised vector.
SPP with levels (1,2,3) yields C*(1+4+9) = C*14 dimensional vectors.
"""

import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from alzheimer_rag.pipelines.vector_pipeline import tensor_to_vector


def test_vector_shape():
    """SPP (1,2,3) should expand (B,C,H,W) -> (C*14,)."""
    C = 128
    dummy = torch.randn(1, C, 7, 7)
    result = tensor_to_vector(dummy, "layer_test", "p1", "Unknown", "/tmp/h.png")
    vec = result["vector"]
    expected_dim = C * (1 + 4 + 9)   # 1792
    assert isinstance(vec, np.ndarray), "vector should be numpy array"
    assert vec.shape == (expected_dim,), f"Expected ({expected_dim},), got {vec.shape}"
    assert result["dimension"] == expected_dim


def test_vector_normalised():
    """L2 norm of the SPP output vector should be ~1."""
    dummy = torch.randn(1, 64, 14, 14)
    result = tensor_to_vector(dummy, "l0", "px", "Unknown", "/fake/path.png")
    norm = float(np.linalg.norm(result["vector"]))
    assert abs(norm - 1.0) < 1e-5, f"Vector not unit length (norm={norm:.6f})"


def test_vector_metadata():
    """Metadata dict should contain all required keys including spp_levels."""
    dummy = torch.randn(1, 32, 7, 7)
    result = tensor_to_vector(dummy, "l_mid", "p2", "Alzheimer's Disease", "/a/b/c.png")
    meta = result["metadata"]
    for key in ("layer_name", "patient_id", "diagnosis", "heatmap_path", "spp_levels"):
        assert key in meta, f"Missing metadata key: {key}"
    assert meta["spp_levels"] == [1, 2, 3]
