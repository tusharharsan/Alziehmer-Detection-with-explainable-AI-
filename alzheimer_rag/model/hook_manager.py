"""
model/hook_manager.py
Attaches PyTorch forward hooks to specific layer indices and
captures the output tensors for downstream analysis.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict, List


class HookManager:
    """
    Manages forward hooks on a list of layer modules.

    Usage
    -----
    manager = HookManager(all_layers, indices=[12, 25, 38, 51], names=["l12",...])
    # run forward pass ...
    captures = manager.get_captures()   # dict[name -> tensor]
    manager.remove()
    """

    def __init__(
        self,
        all_layers: List[nn.Module],
        indices: List[int],
        names: List[str],
    ) -> None:
        assert len(indices) == len(names), "indices and names must have equal length"
        self._captures: Dict[str, torch.Tensor] = {}
        self._handles = []
        self._names_by_index = {idx: name for idx, name in zip(indices, names)}

        for idx, name in zip(indices, names):
            if idx >= len(all_layers):
                raise IndexError(
                    f"Hook index {idx} is out of range "
                    f"(model has {len(all_layers)} flattened layers)"
                )
            layer = all_layers[idx]
            # capture `name` in closure
            handle = layer.register_forward_hook(self._make_hook(name))
            self._handles.append(handle)

    # ------------------------------------------------------------------
    def _make_hook(self, name: str):
        def hook(module, input, output):
            # Detach immediately so we don't carry the computational graph
            self._captures[name] = output.detach()
        return hook

    # ------------------------------------------------------------------
    def get_captures(self) -> Dict[str, torch.Tensor]:
        """Return all tensors captured during the last forward pass."""
        return dict(self._captures)

    def clear(self) -> None:
        """Clear stored tensors (call before each new inference)."""
        self._captures.clear()

    def remove(self) -> None:
        """Remove all hooks from the model (call after inference is done)."""
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __del__(self):
        try:
            self.remove()
        except Exception:
            pass
