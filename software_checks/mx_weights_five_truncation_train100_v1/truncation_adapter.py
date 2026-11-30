"""Two QAT arms with identical shared masters and target-format BN banks.

Only E3M2's code source differs. Each forward starts from current G(W), encodes
the agreed eight-bit source, converts its integer codes/scales with the already
checked truncation core, and decodes once. One identity surrogate backward is
applied to this complete route; G(W)'s original derivative remains active.
"""
from __future__ import annotations

import torch
from torch import nn

import joint_adapter as direct
import truncation_core as core

ARMS = ('A', 'B')
MODES, EVAL_ORDER = direct.MODES, direct.EVAL_ORDER
BITS, SOURCE_BANK, BANK = direct.BITS, direct.SOURCE_BANK, direct.BANK
CODECS, FORMATS = direct.CODECS, direct.FORMATS
TARGET_LAYERS, BN_LAYERS = direct.TARGET_LAYERS, direct.BN_LAYERS
FormatBatchNorm = direct.FormatBatchNorm
WeightModeBatchNorm = FormatBatchNorm
codec, require = direct.codec, direct.require
effective_reference_weight = direct.effective_reference_weight
renamed_state = direct.renamed_state
EXPORT_SCHEMA = 'mx-five-truncation-single-mode-export-v1'


def routes_for_arm(arm):
    require(isinstance(arm, str) and arm in ARMS, 'Kies trainingsarm A of B.')
    return {
        'E4M3': ('E4M3',),
        'E5M2': ('E5M2',),
        'E2M3': ('E4M3', 'E2M3'),
        'E3M2': ('E4M3', 'E3M2') if arm == 'A' else ('E5M2', 'E3M2'),
        'E2M1': ('E4M3', 'E2M3', 'E2M1'),
    }


@torch.no_grad()
def quantize_with_stats(effective, format_name, arm):
    codec(format_name)
    route = routes_for_arm(arm)[format_name]
    source = codec(route[0]).encode_tensor(effective)
    if len(route) == 1:
        return source, []
    return core.apply_route(source, route)


@torch.no_grad()
def quantize_mx(effective, format_name, arm):
    return quantize_with_stats(effective, format_name, arm)[0]


class _RouteIdentitySTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, effective, format_name, arm):
        return quantize_mx(effective, format_name, arm).decode()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        return grad_output.clone(), None, None


def fake_quantize_effective(effective, format_name, arm):
    return _RouteIdentitySTE.apply(effective, format_name, arm)


class JointMXQuantizer(nn.Module):
    def __init__(self, arm='A'):
        super().__init__()
        routes_for_arm(arm)
        self.truncation_arm = arm
        self.weight_format = 'E4M3'
        self.abit = self.wbit = 32

    def forward(self, weight):
        require(self.abit == self.wbit == 32, 'A32/W32-bronvoorbewerking gewijzigd.')
        return fake_quantize_effective(effective_reference_weight(weight),
                                       self.weight_format, self.truncation_arm)


def select_mode(model, name):
    codec(name)
    for module in model.modules():
        if isinstance(module, (JointMXQuantizer, FormatBatchNorm)):
            module.weight_format = name
    model.weight_format = name


def adapt_copy(reference, arm='A'):
    routes_for_arm(arm)
    # The retained adapter performs the original no-RNG tensor-preserving
    # copy and BN-key rename. Replacing stateless quantizers changes no tensor.
    model = direct.adapt_copy(reference)
    for layer in TARGET_LAYERS:
        model.get_submodule(layer).quantize_fn = JointMXQuantizer(arm)
    model.truncation_arm = arm
    select_mode(model, 'E4M3')
    expected, actual = renamed_state(reference.state_dict()), model.state_dict()
    require(set(expected) == set(actual) and all(torch.equal(expected[k], actual[k]) for k in expected),
            'Truncatieadapter wijzigde oorspronkelijke initialisatietensors.')
    return model


@torch.no_grad()
def export_payload(model, name, provenance):
    f = codec(name)
    arm = model.truncation_arm
    route = routes_for_arm(arm)[name]
    encoded, rows, step_reports = {}, [], {}
    for layer in TARGET_LAYERS:
        effective = effective_reference_weight(model.get_submodule(layer).weight.detach())
        mx, stats = quantize_with_stats(effective, name, arm)
        encoded[layer] = mx.payload()
        step_reports[layer] = stats
        # Only retain diagnostics meaningful for the actual route output.
        # Direct-quantizer pre-rounding/clamp estimates are not route counters.
        diagnostic = f.distortion(effective, mx)
        diagnostic.pop('scale_range_clamped_blocks', None)
        diagnostic.pop('out_of_element_range_before_round', None)
        rows.append({'arm': arm, 'weight_format': name, 'weight_bits': BITS[name], 'layer': layer,
                     'source_format': route[0], 'route': '->'.join(route),
                     'scale_exponent_delta': sum(core.STEPS[p] for p in zip(route, route[1:])),
                     'conversion_scale_clamped_blocks_per_step_sum': sum(
                         s['scale_upper_clamped_blocks'] + s['scale_lower_clamped_blocks'] for s in stats),
                     'conversion_zero_scale_canonicalizations_per_step_sum': sum(
                         s['scale_canonicalized_zero_blocks'] for s in stats),
                     **diagnostic})
    excluded = {n + '.weight' for n in TARGET_LAYERS}
    auxiliary = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k not in excluded}
    return {'schema': EXPORT_SCHEMA, 'model': 'svhnq', 'expand': 2,
            'arm': arm, 'weight_format': name, 'mx_format': FORMATS[name], 'weight_bits': BITS[name],
            'activation_bits': 32, 'bn_bank_key': name, 'weight_preprocess': 'original_G(W)',
            'truncation': len(route) > 1, 'route': list(route),
            'scale_policy': core.SCALE_POLICY, 'conversion_step_diagnostics': step_reports,
            'mx_layers': encoded, 'auxiliary_fp32_state': auxiliary,
            'auxiliary_policy': 'all five named BN banks retained; no MX-layer masters',
            'provenance': provenance}, rows


def load_exported_model(models, payload, device):
    require(payload.get('schema') == EXPORT_SCHEMA, 'Onbekend truncatie-exportschema.')
    arm, name = payload['arm'], payload['weight_format']
    f, route = codec(name), routes_for_arm(arm)[name]
    require(payload['model'] == 'svhnq' and payload['expand'] == 2 and payload['activation_bits'] == 32,
            'Afwijkend model-/activatiebeleid.')
    require(payload['mx_format'] == FORMATS[name] and payload['bn_bank_key'] == name
            and payload['weight_bits'] == BITS[name] and payload['truncation'] is (len(route) > 1)
            and payload['route'] == list(route) and payload['scale_policy'] == core.SCALE_POLICY
            and payload['weight_preprocess'] == 'original_G(W)', 'Afwijkend formaat-/route-/BN-beleid.')
    require(tuple(payload['mx_layers']) == TARGET_LAYERS, 'Onvolledige MX-laagselectie.')
    model = adapt_copy(models.svhnq([1, 2, 4, 8, 32], expand=2).to(device), arm)
    expected_aux = set(model.state_dict()) - {n + '.weight' for n in TARGET_LAYERS}
    require(set(payload['auxiliary_fp32_state']) == expected_aux, 'Onvolledige auxiliaire staat of verborgen masters.')
    for layer_name in TARGET_LAYERS:
        layer = model.get_submodule(layer_name)
        mx = f.MXTensor.from_payload(payload['mx_layers'][layer_name], device)
        require(mx.shape == tuple(layer.weight.shape), 'Verkeerde gewichtsvorm.')
        parent, child = layer_name.rsplit('.', 1)
        setattr(model.get_submodule(parent), child, direct.original_adapter.FrozenMXConv(layer, mx))
    missing, unexpected = model.load_state_dict(payload['auxiliary_fp32_state'], strict=False)
    require(set(missing) == {n + '.decoded_weight' for n in TARGET_LAYERS} and not unexpected,
            'Onvolledige exportreconstructie.')
    select_mode(model, name)
    return model.to(device).eval().requires_grad_(False)
