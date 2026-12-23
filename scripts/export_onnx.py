"""Export the trained detector to ONNX so the installed tool runs without PyTorch.

    python scripts/export_onnx.py checkpoints/detector_mix.pt src/hwsd/weights/detector_mix.onnx

Why: `pip install torch` from PyPI pulls the CUDA build (~5 GB). That made the
Claude skill take ~8 minutes to install just to run a 45 MB model on CPU.
onnxruntime is ~20 MB.

The graph has two outputs per 256x64 window:
    logit  (N,)      sigmoid(logit) = P(synthetic)
    cam    (N, h, w) class activation map on layer4

The CAM equals Grad-CAM for this network. ResNet-18 ends in global average pooling
then one linear layer, so d(logit)/d(layer4) is fc.weight / (h*w) at every position.
Grad-CAM's channel weights are therefore fc.weight / (h*w); the 1/(h*w) factor is the
same for every window and disappears when each line's heatmap is normalised to max 1.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from hwsd.detector.lines import CROP_W
from hwsd.detector.model import build_detector


class WithCam(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x):
        n = self.net
        f = n.layer4(n.layer3(n.layer2(n.layer1(n.maxpool(n.relu(n.bn1(n.conv1(x))))))))
        logit = n.fc(torch.flatten(n.avgpool(f), 1)).squeeze(1)
        cam = torch.relu((f * n.fc.weight.view(1, -1, 1, 1)).sum(dim=1))
        return logit, cam


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    a = ap.parse_args()

    net = build_detector(pretrained=False).eval()
    net.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True))
    model = WithCam(net).eval()
    dummy = torch.rand(3, 1, 64, CROP_W)
    torch.onnx.export(model, dummy, a.out, input_names=["windows"], output_names=["logit", "cam"],
                      dynamic_axes={"windows": {0: "n"}, "logit": {0: "n"}, "cam": {0: "n"}},
                      opset_version=17, dynamo=False)

    # Parity check against PyTorch on random windows.
    import onnxruntime as ort
    sess = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
    x = torch.rand(5, 1, 64, CROP_W)
    with torch.no_grad():
        ref_logit, ref_cam = model(x)
    logit, cam = sess.run(None, {"windows": x.numpy()})
    print("max |logit diff| =", float(np.abs(logit - ref_logit.numpy()).max()))
    print("max |cam diff|   =", float(np.abs(cam - ref_cam.numpy()).max()))
    print("wrote", a.out, f"({Path(a.out).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
