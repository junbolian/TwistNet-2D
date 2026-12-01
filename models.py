"""
TwistNet-2D: gated local channel interaction for texture recognition, and the baselines.

All models are trained from scratch.

    TwistNet-18 and its component variants (this file):
        twistnet18               product pairing, learned displacement, AIS (the model of the paper)
        twistnet18_additive      pairing psi(a, b) = a + b over the same 36 pairs
        twistnet18_mix1x1        1x1 conv + BN + ReLU from [z; z~] (16 ch) to the 36 pair channels
        twistnet18_identity      no displacement: pairs formed at the same position
        twistnet18_frozenshift   displacement kernel fixed to a one-pixel shift, not trained
        twistnet18_directional   directional kernel initialization and std-0.01 projection
        twistnet18_dirkernel     directional kernel initialization, default (Kaiming) projection
        twistnet18_smallproj     default (Kaiming) kernels, std-0.01 projection
        twistnet18_noais         without Adaptive Interaction Selection
        twistnet18_nobranch      without the MH-STCI branch and gate (backbone only)

    Baselines (timm, official implementations):
        resnet18, seresnet18, convnextv2_nano, fastvit_sa12, repvit_m1_5, convnext_tiny, swin_tiny

Usage:
    from models import build_model
    model = build_model("twistnet18", num_classes=47, drop_path=0.1)
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


# timm names of the baselines
BASELINES = {
    "resnet18": "resnet18",
    "seresnet18": "seresnet18",
    "convnextv2_nano": "convnextv2_nano",
    "fastvit_sa12": "fastvit_sa12",
    "repvit_m1_5": "repvit_m1_5",
    "convnext_tiny": "convnext_tiny",
    "swin_tiny": "swin_tiny_patch4_window7_224",
}


def conv3x3(in_ch: int, out_ch: int, stride: int = 1, groups: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False, groups=groups)


def conv1x1(in_ch: int, out_ch: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_ch, out_ch, 1, stride, bias=False)


class DropPath(nn.Module):
    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p == 0.0 or not self.training:
            return x
        keep = 1 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
        return x.div(keep) * mask.floor_()


# =============================================================================
# TwistNet components
# =============================================================================

class BasicBlock(nn.Module):
    """Standard ResNet BasicBlock (optional stochastic depth on the residual branch)."""
    expansion = 1

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, downsample: nn.Module = None,
                 drop_path: float = 0.0):
        super().__init__()
        self.conv1 = conv3x3(in_ch, out_ch, stride)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = conv3x3(out_ch, out_ch)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample:
            identity = self.downsample(x)
        return self.relu(self.drop_path(out) + identity)


class Displacement(nn.Module):
    """
    Depthwise 3x3 convolution with a per-channel scale, applied to the second operand of the
    pairing (Eq. 2 of the paper).

    mode = "learned"      : learnable kernel. TwistNet re-initializes it with Kaiming normal
                            unless built with displacement_init="directional".
    mode = "frozen_shift" : kernel fixed to a one-pixel shift, K[1+dy, 1+dx] = 1, not trained.
    Head k uses direction theta_k in {0, 45, 90, 135} degrees, image-array convention
    (x indexes columns, y indexes rows, increasing downward).
    """
    def __init__(self, dim: int, direction: int = 0, kernel_size: int = 3, mode: str = "learned"):
        super().__init__()
        assert mode in ("learned", "frozen_shift"), mode
        self.dim = dim
        self.direction = direction
        self.kernel_size = kernel_size
        self.mode = mode

        self.dwconv = nn.Conv2d(dim, dim, kernel_size, padding=kernel_size // 2,
                                groups=dim, bias=False)
        if mode == "frozen_shift":
            self._init_pure_shift()
            self.dwconv.weight.requires_grad_(False)
        else:
            self._init_directional_kernel()
        self.scale = nn.Parameter(torch.ones(1, dim, 1, 1))

    def _offset(self):
        angle = math.radians([0, 45, 90, 135][self.direction])
        return int(round(math.cos(angle))), int(round(math.sin(angle)))  # (dx, dy)

    def _init_directional_kernel(self):
        """Eq. 3: K[1, 1] = 0.5 and K[1+dy, 1+dx] = 0.5, all other entries zero."""
        with torch.no_grad():
            k = self.kernel_size
            center = k // 2
            self.dwconv.weight.zero_()
            self.dwconv.weight[:, :, center, center] = 0.5
            dx, dy = self._offset()
            ny, nx = center + dy, center + dx
            if 0 <= ny < k and 0 <= nx < k:
                self.dwconv.weight[:, :, ny, nx] = 0.5

    def _init_pure_shift(self):
        with torch.no_grad():
            k = self.kernel_size
            center = k // 2
            self.dwconv.weight.zero_()
            dx, dy = self._offset()
            self.dwconv.weight[:, :, center + dy, center + dx] = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dwconv(x) * self.scale


class STCIHead(nn.Module):
    """
    One STCI head: channel reduction -> displacement -> per-location l2 normalization ->
    pairing over the C_r(C_r+1)/2 pairs i <= j -> concatenation with the normalized features.

    pairing = "product"  : psi(a, b) = a * b (default)
              "additive" : psi(a, b) = a + b, same pairs and parameters
              "mix1x1"   : 1x1 conv + BN + ReLU from [z; z~] (2 C_r channels) to the pair channels
    """
    def __init__(self, in_ch: int, c_red: int = 8, direction: int = 0, use_displacement: bool = True,
                 displacement_mode: str = "learned", pairing: str = "product"):
        super().__init__()
        assert pairing in ("product", "additive", "mix1x1"), pairing
        self.c_red = c_red
        self.use_displacement = use_displacement
        self.pairing = pairing

        self.reduce = nn.Sequential(
            conv1x1(in_ch, c_red),
            nn.BatchNorm2d(c_red),
            nn.ReLU(inplace=True)
        )

        # Attribute names (twist, fo_expand) are kept so that the released checkpoints load.
        if use_displacement:
            self.twist = Displacement(c_red, direction, mode=displacement_mode)
        else:
            self.twist = nn.Identity()

        self.n_pairs = c_red * (c_red + 1) // 2
        idx_i, idx_j = [], []
        for i in range(c_red):
            for j in range(i, c_red):
                idx_i.append(i)
                idx_j.append(j)
        self.register_buffer("idx_i", torch.tensor(idx_i))
        self.register_buffer("idx_j", torch.tensor(idx_j))

        if pairing == "mix1x1":
            self.fo_expand = nn.Sequential(
                conv1x1(2 * c_red, self.n_pairs),
                nn.BatchNorm2d(self.n_pairs),
                nn.ReLU(inplace=True),
            )

        self.out_dim = c_red + self.n_pairs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.reduce(x)
        z_twist = self.twist(z)

        z_norm = F.normalize(z, p=2, dim=1, eps=1e-6)
        z_twist_norm = F.normalize(z_twist, p=2, dim=1, eps=1e-6)

        if self.pairing == "mix1x1":
            pairs = self.fo_expand(torch.cat([z_norm, z_twist_norm], dim=1))
        else:
            z_i = z_norm[:, self.idx_i]
            z_j = z_twist_norm[:, self.idx_j]
            pairs = z_i * z_j if self.pairing == "product" else z_i + z_j

        return torch.cat([z_norm, pairs], dim=1)


class AdaptiveInteractionSelection(nn.Module):
    """AIS: SE-style reweighting of the concatenated paired field, D_mid = max(D/4, 16)."""
    def __init__(self, dim: int, reduction: int = 4):
        super().__init__()
        mid = max(dim // reduction, 16)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(dim, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, dim),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x).view(x.size(0), -1, 1, 1)


class MHSTCI(nn.Module):
    """MH-STCI: K heads concatenated (D = 176 for K = 4, C_r = 8), AIS, GroupNorm, 1x1 projection, BN."""
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        num_heads: int = 4,
        c_red_list: List[int] = None,
        use_ais: bool = True,
        use_displacement: bool = True,
        displacement_mode: str = "learned",
        pairing: str = "product",
    ):
        super().__init__()

        if c_red_list is None:
            c_red_list = [8] * num_heads

        actual_heads = min(num_heads, 4)

        self.heads = nn.ModuleList([
            STCIHead(in_ch, c_red_list[i % len(c_red_list)], direction=i % 4,
                     use_displacement=use_displacement, displacement_mode=displacement_mode,
                     pairing=pairing)
            for i in range(actual_heads)
        ])

        total_dim = sum(h.out_dim for h in self.heads)
        self.ais = AdaptiveInteractionSelection(total_dim) if use_ais else nn.Identity()

        num_groups = min(32, total_dim)
        while total_dim % num_groups != 0 and num_groups > 1:
            num_groups -= 1
        self.norm = nn.GroupNorm(num_groups, total_dim)

        self.proj = nn.Sequential(
            conv1x1(total_dim, out_ch),
            nn.BatchNorm2d(out_ch)
        )

        # Overwritten by TwistNet._init_weights(); kept because it advances the RNG stream, so the
        # initial weights equal those of the runs reported in the paper.
        for m in self.proj.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        field = torch.cat([h(x) for h in self.heads], dim=1)
        field = self.norm(self.ais(field))
        return self.proj(field)


class TwistBlock(nn.Module):
    """ResNet BasicBlock with the gated MH-STCI branch: Y = ReLU(M + sigmoid(gamma) * MH-STCI(H) + S(X))."""
    expansion = 1

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        downsample: nn.Module = None,
        num_heads: int = 4,
        c_red_list: List[int] = None,
        use_ais: bool = True,
        use_displacement: bool = True,
        gate_init: float = -2.0,
        displacement_mode: str = "learned",
        pairing: str = "product",
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.conv1 = conv3x3(in_ch, out_ch, stride)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = conv3x3(out_ch, out_ch)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)

        self.mhstci = MHSTCI(
            out_ch, out_ch,
            num_heads=num_heads,
            c_red_list=c_red_list,
            use_ais=use_ais,
            use_displacement=use_displacement,
            displacement_mode=displacement_mode,
            pairing=pairing,
        )
        self.gate = nn.Parameter(torch.tensor(gate_init))
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        h = self.relu(self.bn1(self.conv1(x)))
        main = self.bn2(self.conv2(h))
        branch = self.mhstci(h) * torch.sigmoid(self.gate)
        if self.downsample:
            identity = self.downsample(x)
        return self.relu(self.drop_path(main + branch) + identity)

    def get_gate_value(self) -> float:
        return torch.sigmoid(self.gate).item()


class TwistNet(nn.Module):
    """
    ResNet-18 layout (7x7 stem, max-pool, widths 64-512, two blocks per stage) with TwistBlocks
    in the stages listed in twist_stages (3 and 4 for TwistNet-18).

    displacement_init = "kaiming"     : the displacement kernels use Kaiming normal, as every
                                        other convolution (default)
                      = "directional" : displacement kernels by Eq. 3
    proj_init_std     = None          : the MH-STCI projection uses Kaiming normal (default)
                      = s             : the MH-STCI projection is drawn from N(0, s^2)
    The directional variant of the paper sets displacement_init="directional" and
    proj_init_std=0.01 together; the two arguments allow each change to be made alone.
    """
    def __init__(
        self,
        layers: List[int] = [2, 2, 2, 2],
        num_classes: int = 47,
        base_width: int = 64,
        twist_stages: Tuple[int, ...] = (3, 4),
        num_heads: int = 4,
        c_red_list: List[int] = None,
        use_ais: bool = True,
        use_displacement: bool = True,
        gate_init: float = -2.0,
        displacement_mode: str = "learned",
        displacement_init: str = "kaiming",
        proj_init_std: float = None,
        pairing: str = "product",
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        assert displacement_init in ("kaiming", "directional"), displacement_init
        self.in_ch = base_width
        self.displacement_mode = displacement_mode
        self.displacement_init = displacement_init
        self.proj_init_std = proj_init_std
        self.pairing = pairing
        n_blocks = sum(layers)
        self._dpr = [drop_path_rate * i / max(n_blocks - 1, 1) for i in range(n_blocks)]
        self._block_idx = 0
        self.twist_stages = set(twist_stages)
        self.num_heads = num_heads
        self.c_red_list = c_red_list or [8, 8, 8, 8]
        self.use_ais = use_ais
        self.use_displacement = use_displacement
        self.gate_init = gate_init

        self.stem = nn.Sequential(
            nn.Conv2d(3, base_width, 7, 2, 3, bias=False),  # 224 -> 112
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)  # 112 -> 56
        )

        widths = [base_width * (2 ** i) for i in range(4)]
        self.layer1 = self._make_layer(1, widths[0], layers[0], 1)
        self.layer2 = self._make_layer(2, widths[1], layers[1], 2)
        self.layer3 = self._make_layer(3, widths[2], layers[2], 2)
        self.layer4 = self._make_layer(4, widths[3], layers[3], 2)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(widths[3], num_classes)

        self._init_weights()
        # _init_weights() re-initializes every Conv2d, including the displacement kernels and the
        # MH-STCI projection. Re-apply the initializations that must survive it.
        self._apply_post_init()

    def _apply_post_init(self):
        for m in self.modules():
            if isinstance(m, Displacement):
                if m.mode == "frozen_shift":
                    m._init_pure_shift()
                elif self.displacement_init == "directional":
                    m._init_directional_kernel()
            if isinstance(m, MHSTCI) and self.proj_init_std is not None:
                for c in m.proj.modules():
                    if isinstance(c, nn.Conv2d):
                        nn.init.normal_(c.weight, std=self.proj_init_std)

    def _next_dp(self) -> float:
        dp = self._dpr[self._block_idx]
        self._block_idx += 1
        return dp

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _make_layer(self, stage_id: int, out_ch: int, blocks: int, stride: int):
        downsample = None
        if stride != 1 or self.in_ch != out_ch:
            downsample = nn.Sequential(
                conv1x1(self.in_ch, out_ch, stride),
                nn.BatchNorm2d(out_ch)
            )

        use_twist = (stage_id in self.twist_stages)
        layers = []
        for b in range(blocks):
            in_ch, s, ds = (self.in_ch, stride, downsample) if b == 0 else (out_ch, 1, None)
            if use_twist:
                layers.append(TwistBlock(
                    in_ch, out_ch, s, ds,
                    self.num_heads, self.c_red_list, self.use_ais, self.use_displacement, self.gate_init,
                    displacement_mode=self.displacement_mode, pairing=self.pairing,
                    drop_path=self._next_dp(),
                ))
            else:
                layers.append(BasicBlock(in_ch, out_ch, s, ds, drop_path=self._next_dp()))
        self.in_ch = out_ch
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return self.fc(x.flatten(1))

    def get_gate_values(self) -> Dict[str, float]:
        return {
            name: m.get_gate_value()
            for name, m in self.named_modules()
            if isinstance(m, TwistBlock)
        }


# TwistNet-18 and its component variants. Each entry overrides TwistNet constructor arguments.
TWISTNET_VARIANTS = {
    "twistnet18": {},
    "twistnet18_additive": {"pairing": "additive"},
    "twistnet18_mix1x1": {"pairing": "mix1x1"},
    "twistnet18_identity": {"use_displacement": False},
    "twistnet18_frozenshift": {"displacement_mode": "frozen_shift"},
    "twistnet18_directional": {"displacement_init": "directional", "proj_init_std": 0.01},
    "twistnet18_dirkernel": {"displacement_init": "directional"},
    "twistnet18_smallproj": {"proj_init_std": 0.01},
    "twistnet18_noais": {"use_ais": False},
    "twistnet18_nobranch": {"twist_stages": ()},
}

MODELS = list(BASELINES)[:5] + ["twistnet18"] + list(BASELINES)[5:]


def build_model(name: str, num_classes: int = 47, drop_path: float = 0.0) -> nn.Module:
    """
    Build a model from scratch. drop_path is the stochastic depth rate; it rises linearly over
    the blocks of TwistNet and is passed as drop_path_rate to timm. A timm constructor that does
    not accept drop_path_rate (RepViT-M1.5) is built without it. The rate actually used is stored
    in model.drop_path_effective.
    """
    name = name.lower().replace("-", "_")

    if name in TWISTNET_VARIANTS:
        cfg = dict(layers=[2, 2, 2, 2], num_classes=num_classes, drop_path_rate=drop_path)
        cfg.update(TWISTNET_VARIANTS[name])
        model = TwistNet(**cfg)
        model.drop_path_effective = drop_path
        return model

    if name not in BASELINES:
        raise ValueError(f"Unknown model: {name}. Available: {list(TWISTNET_VARIANTS) + list(BASELINES)}")

    timm_name = BASELINES[name]
    if drop_path > 0:
        try:
            model = timm.create_model(timm_name, pretrained=False, num_classes=num_classes,
                                      drop_path_rate=drop_path)
            model.drop_path_effective = drop_path
        except TypeError:
            model = timm.create_model(timm_name, pretrained=False, num_classes=num_classes)
            model.drop_path_effective = 0.0
        return model
    model = timm.create_model(timm_name, pretrained=False, num_classes=num_classes)
    model.drop_path_effective = 0.0
    return model


def count_params(model: nn.Module, trainable_only: bool = True) -> int:
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())
