"""
tests/test_hooks.py
Unit test: DenseNet201 loads and forward hooks capture tensors at expected layers.
Uses a random tensor (no real MRI needed).
"""

import sys
from pathlib import Path
import torch
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from alzheimer_rag.model.densenet_model import load_densenet201
from alzheimer_rag.model.hook_manager import HookManager
from alzheimer_rag.config import HOOK_LAYER_INDICES, HOOK_LAYER_NAMES


def test_model_loads():
    device = torch.device("cpu")
    model, all_layers = load_densenet201(device)
    assert model is not None
    assert len(all_layers) > 0
    print(f"  Total flattened layers: {len(all_layers)}")


def test_hooks_capture_tensors():
    device = torch.device("cpu")
    model, all_layers = load_densenet201(device)

    manager = HookManager(all_layers, HOOK_LAYER_INDICES, HOOK_LAYER_NAMES)
    manager.clear()

    dummy_input = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        _ = model(dummy_input)

    captures = manager.get_captures()
    manager.remove()

    # Must capture exactly as many layers as configured
    assert len(captures) == len(HOOK_LAYER_NAMES), (
        f"Expected {len(HOOK_LAYER_NAMES)} captures, got {len(captures)}"
    )

    for name in HOOK_LAYER_NAMES:
        assert name in captures, f"Missing capture for {name}"
        t = captures[name]
        assert t.dim() == 4, f"{name} tensor should be 4D (B,C,H,W), got shape {t.shape}"
        assert t.shape[0] == 1, f"Batch size should be 1, got {t.shape[0]}"
        print(f"  {name}: {tuple(t.shape)}")


def test_hook_index_out_of_range():
    device = torch.device("cpu")
    _, all_layers = load_densenet201(device)
    with pytest.raises(IndexError):
        HookManager(all_layers, indices=[99999], names=["bad"])
