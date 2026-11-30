"""Pure bit-selection conversions for the five-format post-hoc probe.

Only the source MX element codes and source E8M0 scale enter a conversion.
There is no FP32 master, re-encoding, nearest-value search or learned scale.
The fixed scale-exponent offsets follow the retained direct scale policy;
they do not recover discarded exponent information.

Edge policy: add the step offset in an integer type, clamp the scale exponent
to [-127, 127], then canonicalize every all-magnitude-zero target block to
scale 1 (exponent 0). Signed element zeros are preserved. Clamping is reported.
Valid MX encodings can exceed the FP32 emulator's decoded numerical range;
the retained codecs reject such decoded tensors rather than silently repair
them. The numerical tests cover the encoding domain independently in FP64.
"""
from __future__ import annotations

import math
import torch

import mx_e4m3
import mx_e5m2
import mx_format as mx_e2m3
import mx_e3m2
import mx_e2m1


FORMATS = ('E4M3', 'E5M2', 'E2M3', 'E3M2', 'E2M1')
CODECS = dict(zip(FORMATS, (mx_e4m3, mx_e5m2, mx_e2m3, mx_e3m2, mx_e2m1)))
FORMAT_INFO = {
    'E4M3': {'exponent_bits': 4, 'mantissa_bits': 3, 'bias': 7, 'emax': 8},
    'E5M2': {'exponent_bits': 5, 'mantissa_bits': 2, 'bias': 15, 'emax': 15},
    'E2M3': {'exponent_bits': 2, 'mantissa_bits': 3, 'bias': 1, 'emax': 2},
    'E3M2': {'exponent_bits': 3, 'mantissa_bits': 2, 'bias': 3, 'emax': 4},
    'E2M1': {'exponent_bits': 2, 'mantissa_bits': 1, 'bias': 1, 'emax': 2},
}
STEPS = {
    ('E4M3', 'E2M3'): 6,
    ('E2M3', 'E2M1'): 0,
    ('E5M2', 'E3M2'): 11,
    ('E4M3', 'E3M2'): 4,
    ('E3M2', 'E2M1'): 2,
}
SCALE_POLICY = 'source exponent + fixed offset; clamp[-127,127]; zero target block exponent0'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _variant(group, route):
    return {
        'variant': group + '_' + '_'.join(route),
        'group': group,
        'source_format': route[0],
        'target_format': route[-1],
        'route': list(route),
        'scale_exponent_delta': sum(STEPS[pair] for pair in zip(route, route[1:])),
    }


VARIANTS = (
    [_variant('direct', (name,)) for name in FORMATS]
    + [_variant('single', pair) for pair in STEPS]
    + [_variant('chain', route) for route in (
        ('E4M3', 'E2M3', 'E2M1'),
        ('E4M3', 'E3M2', 'E2M1'),
        ('E5M2', 'E3M2', 'E2M1'),
    )]
)
VARIANT_BY_ID = {item['variant']: item for item in VARIANTS}


@torch.no_grad()
def convert_mx(mx, source_format: str, target_format: str):
    """Convert one MX tensor by keeping sign and highest exponent/fraction bits.

    Returns a fresh target codec ``MXTensor`` and JSON-serializable diagnostics.
    Scale diagnostics count blocks, including padded positions in a zero test;
    mandatory positive-zero padding cannot change that zero decision.
    """
    require((source_format, target_format) in STEPS, 'Onbekende truncatiestap.')
    source_codec, target_codec = CODECS[source_format], CODECS[target_format]
    require(isinstance(mx, source_codec.MXTensor), 'MXTensor hoort niet bij het opgegeven bronformaat.')
    mx.validate()
    before, after = FORMAT_INFO[source_format], FORMAT_INFO[target_format]
    se, sm = before['exponent_bits'], before['mantissa_bits']
    te, tm = after['exponent_bits'], after['mantissa_bits']
    delta = STEPS[(source_format, target_format)]
    require(delta == before['emax'] - after['emax'], 'Interne schaaloffset wijkt af van het protocol.')

    value = mx.codes.to(torch.int64)
    sign = value >> (se + sm)
    exponent = ((value >> sm) & ((1 << se) - 1)) >> (se - te)
    mantissa = (value & ((1 << sm) - 1)) >> (sm - tm)
    codes = ((sign << (te + tm)) | (exponent << tm) | mantissa).to(torch.uint8)

    source_scale_exp = mx.scale_codes.to(torch.int32) - 127
    requested_scale_exp = source_scale_exp + delta
    upper = requested_scale_exp > 127
    lower = requested_scale_exp < -127
    target_scale_exp = requested_scale_exp.clamp(-127, 127)
    source_zero = ((mx.codes & ((1 << (se + sm)) - 1)) == 0).all(dim=-1)
    target_zero = ((codes & ((1 << (te + tm)) - 1)) == 0).all(dim=-1)
    canonicalized = target_zero & (target_scale_exp != 0)
    target_scale_exp = torch.where(target_zero, torch.zeros_like(target_scale_exp), target_scale_exp)
    result = target_codec.MXTensor(codes.contiguous(), (target_scale_exp + 127).to(torch.uint8), tuple(mx.shape))
    result.validate()
    stats = {
        'source_format': source_format,
        'target_format': target_format,
        'scale_exponent_delta': delta,
        'nominal_scale_factor': 1 << delta,
        'exponent_bits_removed': se - te,
        'mantissa_bits_removed': sm - tm,
        'blocks': mx.scale_codes.numel(),
        'weight_elements': math.prod(mx.shape),
        'padding_elements': mx.codes.numel() - math.prod(mx.shape),
        'source_zero_blocks': int(source_zero.sum()),
        'target_zero_blocks': int(target_zero.sum()),
        'scale_canonicalized_zero_blocks': int(canonicalized.sum()),
        'scale_upper_clamped_blocks': int(upper.sum()),
        'scale_lower_clamped_blocks': int(lower.sum()),
        'scale_clamped_nonzero_blocks': int(((upper | lower) & ~target_zero).sum()),
        'scale_policy': SCALE_POLICY,
        'FP32_requantization': False,
    }
    return result, stats


@torch.no_grad()
def apply_route(mx, route):
    """Apply the explicitly ordered format route, owning fresh output storage.

    A direct singleton route preserves every code/scale byte, including an
    already valid noncanonical zero scale. Truncation routes apply the stated
    zero canonicalization after each individual step.
    """
    require(isinstance(route, (list, tuple)) and len(route) >= 1, 'Lege of ongeldige route.')
    require(all(isinstance(name, str) and name in CODECS for name in route), 'Onbekend routeformaat.')
    require(isinstance(mx, CODECS[route[0]].MXTensor), 'Verkeerd bronformaat voor route.')
    mx.validate()
    result = CODECS[route[0]].MXTensor(mx.codes.detach().clone(), mx.scale_codes.detach().clone(), tuple(mx.shape))
    reports = []
    for source_format, target_format in zip(route, route[1:]):
        result, statistics = convert_mx(result, source_format, target_format)
        reports.append(statistics)
    return result, reports
