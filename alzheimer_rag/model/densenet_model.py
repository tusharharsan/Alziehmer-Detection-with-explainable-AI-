"""
model/densenet_model.py
Loads pretrained DenseNet201 and exposes the model + a list of all
layer modules so the hook manager can attach to specific indices.
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import DenseNet201_Weights


def load_densenet201(device: torch.device) -> tuple[nn.Module, list[nn.Module]]:
    """
    Load DenseNet201 with ImageNet pretrained weights.

    Returns
    -------
    model : nn.Module
        The full DenseNet201 model in eval mode on `device`.
    all_layers : list[nn.Module]
        Flat list of every child module inside model.features,
        used for hook registration by index.
    """
    weights = DenseNet201_Weights.IMAGENET1K_V1
    model = models.densenet201(weights=weights)
    model.to(device)
    model.eval()

    # Flatten all named children of features into an ordered list.
    # DenseNet201.features is a Sequential of:
    #   conv0, norm0, relu0, pool0, denseblock1, transition1,
    #   denseblock2, transition2, denseblock3, transition3,
    #   denseblock4, norm5
    # We recurse one extra level so we get a richer set of hookable ops.
    all_layers: list[nn.Module] = []
    for child in model.features.children():
        sub_children = list(child.children())
        if sub_children:
            all_layers.extend(sub_children)
        else:
            all_layers.append(child)

    return model, all_layers
