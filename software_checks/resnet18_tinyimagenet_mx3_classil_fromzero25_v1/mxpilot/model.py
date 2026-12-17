"""Mammoth NeurIPS-2020 ResNet-18 topology with the user's MX weight pipeline.

Topology provenance (small-image stem, [2,2,2,2], nf=64, global average pool):
https://github.com/aimagelab/mammoth/blob/neurips2020/backbone/ResNet18.py
Copyright 2020-present, Pietro Buzzega, Matteo Boschini, Angelo Porrello,
Davide Abati, Simone Calderara. Mammoth is distributed under the MIT license.

Changes: interior and projection convolutions use the validated three-format
MX pipeline; all BN layers have three independent banks. Stem convolution and
final linear layer remain raw FP32. FP32 diagnostic evaluation uses raw masters
and the E4M3 BN bank, without recalibration. No pretrained weights are loaded.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .quantization import (
    MX_PRECISIONS, MXWeightQuantizer, canonical_precision, require,
)


class PrecisionBatchNorm2d(nn.Module):
    """Independent affine parameters and running statistics for the three modes."""

    def __init__(self, num_features: int):
        super().__init__()
        self.banks = nn.ModuleDict({p: nn.BatchNorm2d(num_features) for p in MX_PRECISIONS})
        self.precision = "E4M3"

    @property
    def active_bank(self):
        return self.banks["E4M3" if self.precision == "FP32" else self.precision]

    def forward(self, inputs: Tensor) -> Tensor:
        require(self.precision != "FP32" or not self.training,
                "FP32 mag de E4M3-BN-statistieken niet bijtrainen.")
        return self.active_bank(inputs)


class MXConv2d(nn.Conv2d):
    """FP32 master parameter with format-selected, freshly decoded forward weight."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        require(self.bias is None, "De geselecteerde ResNet-convoluties vereisen bias=False.")
        self.quantizer = MXWeightQuantizer()
        self.precision = "E4M3"

    def forward(self, inputs: Tensor) -> Tensor:
        weight = self.quantizer(self.weight, self.precision)
        return self._conv_forward(inputs, weight, self.bias)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = MXConv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = PrecisionBatchNorm2d(planes)
        self.conv2 = MXConv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = PrecisionBatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                MXConv2d(in_planes, planes, 1, stride=stride, bias=False),
                PrecisionBatchNorm2d(planes),
            )

    def forward(self, inputs: Tensor) -> Tensor:
        out = F.relu(self.bn1(self.conv1(inputs)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(inputs)
        return F.relu(out)


class ResNet18MX(nn.Module):
    """Three training precisions, one raw-FP32 diagnostic evaluation mode.

    Use one shared_source_triplet context per minibatch and perform forward /
    backward in E4M3, E2M3, E2M1 order. Optimizer.step belongs AFTER the context.
    Evaluation uses the same three-forward context, then FP32 outside it.
    """

    def __init__(self, num_classes: int = 200):
        super().__init__()
        require(type(num_classes) is int and num_classes > 0, "Ongeldig aantal klassen.")
        self.num_classes = num_classes
        self.nf = 64
        self.in_planes = self.nf
        # Default PyTorch initialization matches the upstream construction.
        self.conv1 = nn.Conv2d(3, self.nf, 3, stride=1, padding=1, bias=False)
        self.bn1 = PrecisionBatchNorm2d(self.nf)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.linear = nn.Linear(512, num_classes)
        self._precision = "E4M3"
        self._triplet = None

    def _make_layer(self, planes: int, num_blocks: int, stride: int):
        layers = []
        for current_stride in [stride] + [1] * (num_blocks - 1):
            layers.append(BasicBlock(self.in_planes, planes, current_stride))
            self.in_planes = planes
        return nn.Sequential(*layers)

    @property
    def precision(self) -> str:
        return self._precision

    @property
    def fc(self):
        """Convenience alias without duplicate state_dict registration."""
        return self.linear

    def set_precision(self, precision: str):
        precision = canonical_precision(precision)
        if self._triplet is not None:
            require(precision != "FP32", "FP32-evaluatie hoort buiten de MX-broncyclus.")
        self._precision = precision
        for module in self.modules():
            if isinstance(module, (MXConv2d, PrecisionBatchNorm2d)):
                module.precision = precision
        return self

    def _quantizers(self):
        return tuple(m.quantizer for m in self.modules() if isinstance(m, MXConv2d))

    @property
    def cache_is_empty(self) -> bool:
        return self._triplet is None and all(q.cache_is_empty for q in self._quantizers())

    def _check_parameter_versions(self):
        if self._triplet is not None:
            expected = self._triplet["parameter_versions"]
            actual = tuple((id(p), p._version) for p in self.parameters())
            require(actual == expected, "Parameters gewijzigd binnen broncyclus; optimizer.step moet erna.")

    def _before_forward(self, inputs: Tensor):
        require(inputs.dtype == torch.float32, "A32 vereist FP32-invoer.")
        require(inputs.ndim == 4 and inputs.shape[1] == 3, "Verwacht NCHW-invoer met drie kanalen.")
        require(not torch.is_autocast_enabled(inputs.device.type), "AMP is niet toegestaan in deze proef.")
        require(all(p.dtype == torch.float32 for p in self.parameters()), "Alle masters moeten FP32 zijn.")
        require(self.precision != "FP32" or not self.training,
                "FP32 is uitsluitend evaluatie; gebruik model.eval().")
        if self._triplet is not None:
            require(self.training == self._triplet["training"], "Train/eval gewijzigd binnen broncyclus.")
            index = self._triplet["passes"]
            require(index < 3, "Meer dan drie forwards in dezelfde MX-broncyclus.")
            require(self.precision == MX_PRECISIONS[index],
                    "Broncyclus vereist passvolgorde E4M3, E2M3, E2M1.")
            self._check_parameter_versions()

    def forward(self, inputs: Tensor) -> Tensor:
        self._before_forward(inputs)
        out = F.relu(self.bn1(self.conv1(inputs)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, out.shape[2])
        out = self.linear(out.view(out.size(0), -1))
        if self._triplet is not None:
            self._triplet["passes"] += 1
            expected = list(MX_PRECISIONS[:self._triplet["passes"]])
            for quantizer in self._quantizers():
                require(quantizer._used_precisions == expected,
                        "Niet alle MX-lagen gebruiken dezelfde broncyclus.")
                quantizer._assert_codes_unchanged()
        return out

    @contextmanager
    def shared_source_triplet(self):
        require(self.cache_is_empty, "Oude of geneste MX-broncyclus.")
        quantizers = self._quantizers()
        initial_encodings = sum(q.high_encodings for q in quantizers)
        audit = {
            "passes": 0,
            "training_order": list(MX_PRECISIONS),
            "high_encodings": 0,
            "exponent_derivations": 0,
            "mantissa_derivations": 0,
            "scale_exponent_offset": 6,
            "scale_factor": 64,
            "no_direct_lower_quantizer": True,
            "source_cache_cleared": False,
        }
        self._triplet = {
            "training": self.training,
            "passes": 0,
            "parameter_versions": tuple((id(p), p._version) for p in self.parameters()),
        }
        try:
            for quantizer in quantizers:
                quantizer._begin_source_cycle()
            yield audit
            require(self._triplet["passes"] == 3, "Onvolledige MX-broncyclus: verwacht drie forwards.")
            require(self.training == self._triplet["training"], "Train/eval gewijzigd binnen broncyclus.")
            self._check_parameter_versions()
            for quantizer in quantizers:
                quantizer._assert_codes_unchanged()
            audit["passes"] = 3
            audit["high_encodings"] = sum(q.high_encodings for q in quantizers) - initial_encodings
            require(audit["high_encodings"] == len(quantizers), "Niet exact een E4-bron per MX-laag.")
            audit["exponent_derivations"] = len(quantizers)
            audit["mantissa_derivations"] = len(quantizers)
        finally:
            for quantizer in quantizers:
                quantizer._reset_cache()
            self._triplet = None
            audit["source_cache_cleared"] = True

    def manifest(self) -> dict:
        mx_layers = [
            {"name": name, "shape": list(module.weight.shape), "weights": module.weight.numel(),
             "kernel_size": list(module.kernel_size), "stride": list(module.stride)}
            for name, module in self.named_modules() if isinstance(module, MXConv2d)
        ]
        bn_layers = [name for name, module in self.named_modules()
                     if isinstance(module, PrecisionBatchNorm2d)]
        return {
            "architecture": "Mammoth_neurips2020_ResNet18_small_image_nf64",
            "source_url": "https://github.com/aimagelab/mammoth/blob/neurips2020/backbone/ResNet18.py",
            "num_classes": self.num_classes,
            "stem": "3x3_stride1_padding1_no_maxpool",
            "stage_blocks": [2, 2, 2, 2],
            "stage_widths": [64, 128, 256, 512],
            "mx_layers": mx_layers,
            "mx_layer_count": len(mx_layers),
            "mx_weight_count": sum(x["weights"] for x in mx_layers),
            "raw_fp32_layers": ["conv1", "linear"],
            "bn_layers": bn_layers,
            "bn_layer_count": len(bn_layers),
            "bn_banks": list(MX_PRECISIONS),
            "fp32_eval": "raw_FP32_masters_bypass_G_and_quantization_E4M3_BN_no_recalibration",
            "weight_preprocess": "tanh(W)/maxabs(tanh(W))*meanabs(W).detach;zero_guard",
            "block_size": 32,
            "scale_exponent_offset": 6,
            "scale_offset_overflow": "hard_error_no_clamp_no_wrap",
            "activation_bits": 32,
            "master_bits": 32,
            "parameter_count": sum(p.numel() for p in self.parameters()),
        }
