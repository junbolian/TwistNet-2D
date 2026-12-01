#!/usr/bin/env python3
"""
Smoke test: build every model, check parameter counts (47 classes), initialization, frozen
parameters and a forward pass on CPU.

    python test_models.py
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import (MHSTCI, Displacement, MODELS, TWISTNET_VARIANTS, TwistBlock, build_model,
                    count_params)

# Total parameters for 47 classes, as reported in the paper
EXPECTED_PARAMS = {
    "resnet18": 11_200_623, "seresnet18": 11_290_735, "convnextv2_nano": 15_012_927,
    "fastvit_sa12": 10_604_143, "repvit_m1_5": 13_666_654, "twistnet18": 11_588_963,
    "convnext_tiny": 27_856_271, "swin_tiny": 27_555_497,
    "twistnet18_additive": 11_588_963, "twistnet18_mix1x1": 11_599_331,
    "twistnet18_identity": 11_587_683, "twistnet18_frozenshift": 11_588_963,
    "twistnet18_directional": 11_588_963, "twistnet18_dirkernel": 11_588_963,
    "twistnet18_smallproj": 11_588_963, "twistnet18_noais": 11_526_131,
    "twistnet18_nobranch": 11_200_623,
}


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def main():
    x = torch.randn(2, 3, 224, 224)
    for name in MODELS + [n for n in TWISTNET_VARIANTS if n != "twistnet18"]:
        m = build_model(name, num_classes=47).eval()
        n_total = count_params(m, trainable_only=False)
        check(n_total == EXPECTED_PARAMS[name], f"{name}: {n_total} parameters, expected {EXPECTED_PARAMS[name]}")
        with torch.no_grad():
            y = m(x)
        check(tuple(y.shape) == (2, 47), f"{name}: output shape {tuple(y.shape)}")
        print(f"{name:<26} {n_total / 1e6:6.2f}M  ok")

    # Default TwistNet-18: Kaiming init everywhere (kernels not directional), gate sigmoid(-2)
    m = build_model("twistnet18")
    disp = [d for d in m.modules() if isinstance(d, Displacement)]
    check(len(disp) == 16, "16 displacement kernels (4 TwistBlocks x 4 heads)")
    check(not all(torch.all(d.dwconv.weight[:, 0, 1, 1] == 0.5) for d in disp), "default kernels must be Kaiming")
    check(all(abs(b.get_gate_value() - torch.sigmoid(torch.tensor(-2.0)).item()) < 1e-6
              for b in m.modules() if isinstance(b, TwistBlock)), "gate init -2")

    # Directional variant: Eq. 3 kernels and std-0.01 projection
    m = build_model("twistnet18_directional")
    check(all(torch.all(d.dwconv.weight[:, 0, 1, 1] == 0.5) for d in m.modules() if isinstance(d, Displacement)),
          "directional kernels")
    check(all(abs(h.proj[0].weight.std().item() - 0.01) < 2e-3 for h in m.modules() if isinstance(h, MHSTCI)),
          "projection std 0.01")

    # Frozen shift: kernels are one-pixel shifts and not trained
    m = build_model("twistnet18_frozenshift")
    for d in (d for d in m.modules() if isinstance(d, Displacement)):
        check(not d.dwconv.weight.requires_grad and d.dwconv.weight.sum().item() == d.dim,
              "frozen one-pixel shift")

    # timm ResNet-18 starts the last BN scale of each block at zero
    r = build_model("resnet18")
    check(all(torch.all(b.bn2.weight == 0) for layer in (r.layer1, r.layer2, r.layer3, r.layer4) for b in layer),
          "timm resnet18 zero-init of the last BN")
    print("all checks passed")


if __name__ == "__main__":
    main()
