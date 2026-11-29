"""Real-vs-synthetic handwriting classifier.

Baseline: ImageNet-pretrained ResNet-18 with a single-logit head.

Why ResNet-18 and not something bigger: ~11M params trains comfortably on a 6 GB
RTX 2060 at batch 64, and the baseline should be boring so the improvements in
M5 (noise-residual branch, patch voting) are measurable against it.

Output is one logit: sigmoid(logit) = P(synthetic). One logit + BCEWithLogitsLoss
is numerically safer than softmax over two classes and makes threshold tuning
(for the 1% false-positive target) a single number.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def build_detector(pretrained: bool = True) -> nn.Module:
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = resnet18(weights=weights)

    # Handwriting is grayscale. Instead of throwing away the pretrained first conv,
    # collapse its RGB filters into one channel by summing them. A gray image
    # replicated to RGB would produce the same activations, so the pretrained
    # features still apply, at 1/3 the input cost.
    old = net.conv1
    net.conv1 = nn.Conv2d(1, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
    with torch.no_grad():
        net.conv1.weight.copy_(old.weight.sum(dim=1, keepdim=True))

    net.fc = nn.Linear(net.fc.in_features, 1)
    return net


@torch.no_grad()
def predict_proba(model: nn.Module, batch: torch.Tensor) -> torch.Tensor:
    """batch: (N, 1, H, W) float in [0, 1]. Returns P(synthetic) per image."""
    model.eval()
    return torch.sigmoid(model(batch)).squeeze(1)
