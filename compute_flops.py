#!/usr/bin/env python3
"""
Parameters and FLOPs of every model at 224x224 input with 47 classes (fvcore).

    python compute_flops.py

fvcore counts one fused multiply-add as one FLOP and does not count the element-wise
normalization, division and sigmoid of the branch.
"""

import sys
from pathlib import Path

import torch
from fvcore.nn import FlopCountAnalysis

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import MODELS, TWISTNET_VARIANTS, build_model, count_params


def compute_flops(model, input_size=(1, 3, 224, 224)) -> int:
    fca = FlopCountAnalysis(model.eval(), torch.randn(*input_size))
    fca.unsupported_ops_warnings(False)
    fca.uncalled_modules_warnings(False)
    return int(fca.total())


def main():
    names = MODELS + [n for n in TWISTNET_VARIANTS if n != "twistnet18"]
    rows = {}
    print(f"{'model':<26}{'params (trainable)':>20}{'params (total)':>16}{'FLOPs':>10}")
    for n in names:
        m = build_model(n, num_classes=47)
        with torch.no_grad():
            fl = compute_flops(m)
        rows[n] = (count_params(m), count_params(m, trainable_only=False), fl)
        print(f"{n:<26}{rows[n][0] / 1e6:>19.2f}M{rows[n][1] / 1e6:>15.2f}M{fl / 1e9:>9.2f}G")
    p0, _, f0 = rows["resnet18"]
    p1, _, f1 = rows["twistnet18"]
    print(f"\nTwistNet-18 over ResNet-18: +{100 * (p1 / p0 - 1):.1f}% parameters, "
          f"+{100 * (f1 / f0 - 1):.1f}% FLOPs")


if __name__ == "__main__":
    main()
