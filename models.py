"""
PyTorch models (revised protocol).
  * ResNet-18/34/50/101/152 : torchvision implementations, weights=None.
  * plain_cnn, vgg16 : NON-residual baselines (Reviewer 2).
    vgg16 is vgg16_bn (with BatchNorm) so that it trains from scratch.

ALL models are trained FROM SCRATCH (random initialisation, no ImageNet
weights, no layer freezing, no extra regularisation besides BatchNorm).

Input : (N, 1, H, W) normalised 2-D feature, H, W >= 32. The first module
        repeats it to 3 channels (the "RGB" trick of the paper) without
        holding a 3x copy in memory.
Output: logits (num_classes); softmax is applied in the loss / at evaluation.

Run `python models.py` to print the parameter counts of the 20-class models
actually used (Table 3 of the paper lists 1000-class ImageNet-head counts).
"""
import torch
import torch.nn as nn
import torchvision.models as tvm

NUM_CLASSES = 20


class Expand3(nn.Module):
    """(N,1,H,W) -> (N,3,H,W) by repetition (a view, no copy)."""
    def forward(self, x):
        return x.expand(-1, 3, -1, -1) if x.shape[1] == 1 else x


def _plain_cnn(num_classes):
    layers, c_in = [], 3
    for c_out in (32, 64, 128, 256):
        layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                   nn.BatchNorm2d(c_out), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        c_in = c_out
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(c_in, num_classes))


def _vgg16(num_classes):
    base = tvm.vgg16_bn(weights=None)
    return nn.Sequential(base.features, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(512, num_classes))


_RESNETS = {18: tvm.resnet18, 34: tvm.resnet34, 50: tvm.resnet50,
            101: tvm.resnet101, 152: tvm.resnet152}


def build_model(name, num_classes=NUM_CLASSES):
    """resnet18 | resnet34 | resnet50 | resnet101 | resnet152 | plain_cnn | vgg16"""
    if name.startswith("resnet"):
        depth = int(name[6:])
        if depth not in _RESNETS:
            raise ValueError("depth must be one of 18, 34, 50, 101, 152")
        net = _RESNETS[depth](weights=None, num_classes=num_classes)
    elif name == "plain_cnn":
        net = _plain_cnn(num_classes)
    elif name == "vgg16":
        net = _vgg16(num_classes)
    else:
        raise ValueError(f"unknown model {name}")
    return nn.Sequential(Expand3(), net)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for n in ("resnet18", "resnet34", "resnet50", "resnet101", "resnet152",
              "plain_cnn", "vgg16"):
        m = build_model(n)
        out = m(torch.randn(2, 1, 32, 44))
        print(f"{n:10s} trainable params = {count_params(m):>12,}  out = {tuple(out.shape)}")
