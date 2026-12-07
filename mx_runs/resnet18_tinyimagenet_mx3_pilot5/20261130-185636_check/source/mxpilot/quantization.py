"""Validated legacy G(W), E4 source and scale64 truncation, for arbitrary layers.

Numerical provenance: mx_triple_scale64_pilot5_v1/mx_adapter.py,
trunc_adapter.py and posthoc_truncation.py from the user's validated bundle.
The three numerical codecs in .codecs are copied without modification.

Each precision computes a fresh differentiable G(W). Only detached integer
codes and E8M0 scale bytes are shared between passes. The surrogate derivative
is identity to G(W), NOT multiplication by 64. This is an FP32 emulator, not a
packed low-precision compute kernel. Group size is fixed at the legacy B=32.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from .codecs import mx_e4m3 as high
from .codecs import mx_format as middle
from .codecs import mx_e2m1 as low

MX_PRECISIONS = ("E4M3", "E2M3", "E2M1")
ALL_PRECISIONS = MX_PRECISIONS + ("FP32",)
BLOCK_SIZE = 32
SCALE_EXPONENT_OFFSET = 6
SCALE_FACTOR = 64
CODECS = {"E4M3": high, "E2M3": middle, "E2M1": low}
require = high.require


def canonical_precision(precision: str) -> str:
    require(isinstance(precision, str), "Precisie moet een formaatnaam zijn.")
    result = precision.upper()
    require(result in ALL_PRECISIONS, "Onbekende precisie: " + repr(precision))
    return result


def effective_reference_weight(weight: Tensor) -> Tensor:
    """Exact legacy G(W); the detached mean must not contribute gradients.

    No epsilon is added to a nonzero layer. The zero guard replaces only a
    zero divisor by one, preserving the previously validated zero behavior.
    """
    require(weight.dtype == torch.float32, "FP32-mastergewichten vereist.")
    require(weight.ndim >= 2 and weight.numel() > 0, "Lege/ongeldige gewichtstensor.")
    require(bool(torch.isfinite(weight).all()), "Niet-eindige FP32-mastergewichten.")
    e = torch.mean(torch.abs(weight)).detach()
    bounded = torch.tanh(weight)
    maximum = torch.max(torch.abs(bounded))
    divisor = torch.where(maximum == 0, torch.ones_like(maximum), maximum)
    return (bounded / divisor) * e


def shifted_scale_codes(source: high.MXTensor) -> Tensor:
    """Exact E8M0 exponent +6, including zero blocks; never clip or wrap."""
    require(isinstance(source, high.MXTensor), "E4M3-bron vereist voor schaaloffset.")
    source.validate()
    shifted = source.scale_codes.to(torch.int32) + SCALE_EXPONENT_OFFSET
    require(bool((shifted <= 254).all()),
            "Schaal x64 valt buiten eindig E8M0-bereik; geen clipping of uint8-wrap toegestaan.")
    return shifted.to(torch.uint8)


def code_chain(source: high.MXTensor) -> dict:
    """Keep exponent MSBs, add six to the source scale, then drop two mantissa bits.

    E4: [s e3 e2 e1 e0 m2 m1 m0] -> E2M3: [s e3 e2 m2 m1 m0]
    E2M3: [s e3 e2 m2 m1 m0] -> E2M1: [s e3 e2 m2]
    No lower-format encoder, re-rounding, or independent scale selection occurs.
    """
    require(isinstance(source, high.MXTensor), "E4M3-bron vereist voor truncatie.")
    source.validate()
    c = source.codes.to(torch.int64)
    sign, exponent, mantissa = c >> 7, (c >> 3) & 15, c & 7
    middle_codes = ((sign << 5) | ((exponent >> 2) << 3) | mantissa).to(torch.uint8)
    scales = shifted_scale_codes(source)
    middle_value = middle.MXTensor(middle_codes, scales, source.shape)
    middle_value.validate()
    low_codes = (middle_value.codes.to(torch.int64) >> 2).to(torch.uint8)
    low_value = low.MXTensor(low_codes, middle_value.scale_codes.clone(), source.shape)
    low_value.validate()
    return {"E4M3": source, "E2M3": middle_value, "E2M1": low_value}


def encode_chain(effective: Tensor) -> dict:
    """Exactly one E4M3 RNE encoding, followed by integer derivation."""
    return code_chain(high.encode_tensor(effective))


class _CachedCodeSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, effective: Tensor, codes: Tensor, scales: Tensor, precision: str) -> Tensor:
        require(effective.dtype == torch.float32, "FP32 G(W) vereist.")
        # Exact decoded output. Avoid the cancellation in q + (w - w.detach()).
        return CODECS[precision].MXTensor(codes, scales, tuple(effective.shape)).decode()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gradient: Tensor):
        return gradient.clone(), None, None, None


def decode_with_identity_ste(effective: Tensor, encoded, precision: str) -> Tensor:
    precision = canonical_precision(precision)
    require(precision in CODECS, "FP32-evaluatie mag geen MX-STE gebruiken.")
    require(isinstance(encoded, CODECS[precision].MXTensor), "Onjuist codeformaat voor STE.")
    require(tuple(effective.shape) == encoded.shape, "Gewichtsvorm en codevorm verschillen.")
    return _CachedCodeSTE.apply(effective, encoded.codes, encoded.scale_codes, precision)


class MXWeightQuantizer(nn.Module):
    """One layer's detached source cache, managed by ResNet18MX's context.

    Cache tensors are deliberately ordinary attributes, not persistent buffers.
    Saving a model stores FP32 masters and BN state, never temporary code chains.
    """

    def __init__(self):
        super().__init__()
        self.high_encodings = 0
        self._reset_cache()

    def _reset_cache(self):
        self._cycle_active = False
        self._chain = None
        self._source_key = None
        self._code_versions = None
        self._used_precisions = []

    @property
    def cache_is_empty(self) -> bool:
        return not self._cycle_active and self._chain is None and not self._used_precisions

    def _begin_source_cycle(self):
        require(self.cache_is_empty, "Oude of geneste MX-broncache.")
        self._cycle_active = True

    def _assert_codes_unchanged(self):
        require(self._chain is not None, "Ontbrekende MX-broncache.")
        actual = {p: (x.codes._version, x.scale_codes._version) for p, x in self._chain.items()}
        require(actual == self._code_versions, "Gecachte codes of schalen gewijzigd.")

    def _encode(self, effective: Tensor):
        result = encode_chain(effective)
        self.high_encodings += 1
        return result

    def forward(self, weight: Tensor, precision: str) -> Tensor:
        precision = canonical_precision(precision)
        if precision == "FP32":
            require(not self.training, "FP32 is uitsluitend evaluatie, geen trainingsmodus.")
            require(not self._cycle_active, "FP32 moet buiten de MX-broncyclus worden uitgevoerd.")
            return weight  # RAW master: deliberately bypass both G(W) and quantization.

        effective = effective_reference_weight(weight)
        if self._cycle_active:
            require(precision not in self._used_precisions, "Dubbele precisie in dezelfde broncyclus.")
            key = (id(weight), weight._version, weight.device, weight.dtype, tuple(weight.shape))
            if self._chain is None:
                self._chain = self._encode(effective)
                self._source_key = key
                self._code_versions = {
                    p: (x.codes._version, x.scale_codes._version) for p, x in self._chain.items()
                }
            else:
                require(key == self._source_key, "FP32-master gewijzigd tussen precisiepasses.")
                self._assert_codes_unchanged()
            encoded = self._chain[precision]
            self._used_precisions.append(precision)
        else:
            encoded = self._encode(effective)[precision]
        return decode_with_identity_ste(effective, encoded, precision)

