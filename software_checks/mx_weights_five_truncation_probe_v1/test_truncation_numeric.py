"""Independent exhaustive oracle for the five agreed bit-truncation maps.

Oracle code uses strings for bit selection and fractions for decoded values.
It does not call the production conversion to construct expected answers.
All finite source codes and all 255 valid E8M0 scales are covered, including
scales whose valid MX values cannot be represented by the FP32 emulator.
No dataset or trained model is used in these numerical tests.
"""
from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import time

import torch
import truncation_core as core


# Independent protocol constants; do not import the production field table.
LAYOUT = {
    'E4M3': (4, 3, 7), 'E5M2': (5, 2, 15),
    'E2M3': (2, 3, 1), 'E3M2': (3, 2, 3), 'E2M1': (2, 1, 1),
}
EXPECTED_STEPS = (
    ('E4M3', 'E2M3', 6), ('E2M3', 'E2M1', 0),
    ('E5M2', 'E3M2', 11), ('E4M3', 'E3M2', 4),
    ('E3M2', 'E2M1', 2),
)


def _assert(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def _pow2(exponent):
    return Fraction(2 ** exponent, 1) if exponent >= 0 else Fraction(1, 2 ** (-exponent))


def finite_codes(name):
    e, m, _ = LAYOUT[name]
    result = list(range(2 ** (1 + e + m)))
    if name == 'E4M3':
        result = [value for value in result if value not in (127, 255)]
    elif name == 'E5M2':
        result = [value for value in result if value not in (124, 125, 126, 127, 252, 253, 254, 255)]
    return result


def oracle_bits(code, source, target):
    """Bit-string slicing, independent of the production shifts/masks."""
    se, sm, _ = LAYOUT[source]
    te, tm, _ = LAYOUT[target]
    binary = format(code, f'0{1 + se + sm}b')
    return int(binary[0] + binary[1:1 + te] + binary[1 + se:1 + se + tm], 2)


def oracle_value(code, name, scale_exp=0):
    e, m, bias = LAYOUT[name]
    binary = format(code, f'0{1 + e + m}b')
    sign = -1 if binary[0] == '1' else 1
    exponent = int(binary[1:1 + e], 2)
    fraction = Fraction(int(binary[1 + e:], 2), 2 ** m)
    if exponent == 0:
        value = fraction * _pow2(1 - bias)
    else:
        value = (1 + fraction) * _pow2(exponent - bias)
    return sign * value * _pow2(scale_exp)


def _is_negative_code(code, name):
    e, m, _ = LAYOUT[name]
    return format(code, f'0{1 + e + m}b')[0] == '1'


def _oracle_float(code, name, scale_exp=0):
    value = float(oracle_value(code, name, scale_exp))
    return math.copysign(value, -1.0) if value == 0 and _is_negative_code(code, name) else value


def oracle_block(codes, scale_code, source, target, delta):
    target_codes = [oracle_bits(value, source, target) for value in codes]
    exponent = min(127, max(-127, scale_code - 127 + delta))
    if all(oracle_value(value, target) == 0 for value in target_codes):
        exponent = 0
    return target_codes, exponent + 127


def _decode_fp64(mx, name):
    # A lookup of Python powers of two avoids any backend-specific ldexp
    # behavior; every relevant power and scaled local code is exact in FP64.
    powers = torch.tensor([2.0 ** (value - 127) for value in range(255)],
                          dtype=torch.float64, device=mx.codes.device)
    values = core.CODECS[name].decode_elements(mx.codes) * powers[mx.scale_codes.long()][..., None]
    return values.reshape(mx.shape[0], -1)[:, :math.prod(mx.shape[1:])].reshape(mx.shape)


def _all_code_scale_pairs(name, device):
    values = finite_codes(name)
    count = len(values) * 255
    codes = torch.zeros((count, 1, 32), dtype=torch.uint8, device=device)
    codes[:, 0, 0] = torch.tensor(values, dtype=torch.uint8, device=device).repeat(255)
    scales = torch.arange(255, dtype=torch.uint8, device=device).repeat_interleave(len(values)).reshape(count, 1)
    mx = core.CODECS[name].MXTensor(codes, scales, (count, 1))
    mx.validate()
    return mx, values


def _assert_same_mx(left, right, label):
    _assert(left.shape == right.shape, label + ': shape')
    _assert(torch.equal(left.codes, right.codes), label + ': elementcodes')
    _assert(torch.equal(left.scale_codes, right.scale_codes), label + ': scale codes')


def _expect_failure(call, label, contains=None):
    try:
        call()
    except (ValueError, RuntimeError) as exc:
        if contains is not None:
            _assert(contains in str(exc), label + ': unexpected rejection ' + str(exc))
        return
    raise AssertionError(label + ': malformed or unsupported input accepted')


def _check_step(source, target, delta, device):
    mx, source_codes = _all_code_scale_pairs(source, device)
    before_codes, before_scales = mx.codes.clone(), mx.scale_codes.clone()
    converted, statistics = core.convert_mx(mx, source, target)
    expected_codes_one = [oracle_bits(value, source, target) for value in source_codes]
    expected_codes, expected_scales, expected_values = [], [], []
    zeros = [oracle_value(value, target) == 0 for value in expected_codes_one]
    for scale_code in range(255):
        for code, zero in zip(expected_codes_one, zeros):
            exponent = 0 if zero else min(127, max(-127, scale_code - 127 + delta))
            expected_codes.append(code)
            expected_scales.append(exponent + 127)
            expected_values.append(_oracle_float(code, target, exponent))
    expect_codes = torch.tensor(expected_codes, dtype=torch.uint8, device=device)
    expect_scales = torch.tensor(expected_scales, dtype=torch.uint8, device=device)
    expected_fp64 = torch.tensor(expected_values, dtype=torch.float64, device=device).reshape(-1, 1)
    _assert(torch.equal(converted.codes[:, 0, 0], expect_codes), source + '→' + target + ': oracle codes')
    _assert(torch.equal(converted.scale_codes[:, 0], expect_scales), source + '→' + target + ': oracle scales')
    _assert(bool((converted.codes[:, 0, 1:] == 0).all()), 'Positive zero padding not preserved')
    values64 = _decode_fp64(converted, target)
    _assert(torch.equal(values64, expected_fp64), source + '→' + target + ': Fraction-decoded values')
    _assert(torch.equal(torch.signbit(values64), torch.signbit(expected_fp64)), 'Signed-zero/sign mismatch')
    _assert(torch.equal(mx.codes, before_codes) and torch.equal(mx.scale_codes, before_scales), 'Source mutated')

    # Check the actual retained FP32 decoder on its complete representable
    # subset. Valid encodings beyond FP32 are tested for explicit rejection.
    expected_fp32 = expected_fp64.to(torch.float32)
    finite_mask = torch.isfinite(expected_fp32[:, 0])
    finite_mx = core.CODECS[target].MXTensor(converted.codes[finite_mask].clone(),
                                          converted.scale_codes[finite_mask].clone(),
                                          (int(finite_mask.sum()), 1))
    decoded32 = finite_mx.decode()
    _assert(torch.equal(decoded32, expected_fp32[finite_mask]), 'FP32 decoder disagrees with exact rounding')
    _assert(torch.equal(torch.signbit(decoded32), torch.signbit(expected_fp32[finite_mask])), 'FP32 signed zero lost')
    overflows = int((~finite_mask).sum())
    if overflows:
        index = int(torch.nonzero(~finite_mask, as_tuple=False)[0, 0])
        invalid_fp32 = core.CODECS[target].MXTensor(converted.codes[index:index + 1].clone(),
                                                  converted.scale_codes[index:index + 1].clone(), (1, 1))
        _expect_failure(invalid_fp32.decode, 'FP32 overflow rejected', 'FP32')

    roundtrip = core.CODECS[target].MXTensor.from_payload(converted.payload(), device)
    _assert_same_mx(converted, roundtrip, 'Packed payload roundtrip')
    nonzero_per_scale = sum(not value for value in zeros)
    _assert(statistics['blocks'] == len(expected_codes), 'Block statistics')
    _assert(statistics['scale_upper_clamped_blocks'] == delta * len(source_codes), 'Upper clamp statistics')
    _assert(statistics['scale_lower_clamped_blocks'] == 0, 'Lower clamp statistics')
    _assert(statistics['scale_clamped_nonzero_blocks'] == delta * nonzero_per_scale, 'Nonzero clamp statistics')
    _assert(statistics['target_zero_blocks'] == 255 * sum(zeros), 'Zero block statistics')
    _assert(statistics['FP32_requantization'] is False, 'Unexpected requantization marker')
    return {
        'source_format': source, 'target_format': target, 'scale_exponent_delta': delta,
        'finite_source_codes': len(source_codes), 'valid_E8M0_scales': 255,
        'code_scale_pairs': len(expected_codes), 'exact_oracle_codes_scales_values': 'PASS',
        'source_unchanged': True, 'signed_zero_and_padding': 'PASS', 'packed_roundtrip': 'PASS',
        'finite_FP32_decodes_checked': int(finite_mask.sum()),
        'valid_MX_pairs_outside_finite_FP32': overflows,
        'FP32_overflow_rejection': 'PASS' if overflows else 'not_applicable',
        'clamp_and_zero_canonicalization_counts': 'PASS',
    }


def _check_chains(device):
    a_route = ['E4M3', 'E2M3', 'E2M1']
    b_route = ['E4M3', 'E3M2', 'E2M1']
    c_route = ['E5M2', 'E3M2', 'E2M1']
    comparisons = []
    source, source_codes = _all_code_scale_pairs('E4M3', device)
    a, _ = core.apply_route(source, a_route)
    b, _ = core.apply_route(source, b_route)
    _assert_same_mx(a, b, 'Both full E4M3 routes')
    _assert(torch.equal(_decode_fp64(a, 'E2M1'), _decode_fp64(b, 'E2M1')), 'Full E4M3 route values')
    _assert(torch.equal(torch.signbit(_decode_fp64(a, 'E2M1')), torch.signbit(_decode_fp64(b, 'E2M1'))),
            'Full E4M3 route signed values')
    for route in (a_route, b_route, c_route):
        original, codes = _all_code_scale_pairs(route[0], device)
        output, steps = core.apply_route(original, route)
        expected_code_list, expected_scale_list = [], []
        for scale in range(255):
            for initial in codes:
                state_codes, state_scale = [initial] + [0] * 31, scale
                for src, dst in zip(route, route[1:]):
                    delta = next(d for s, t, d in EXPECTED_STEPS if s == src and t == dst)
                    state_codes, state_scale = oracle_block(state_codes, state_scale, src, dst, delta)
                expected_code_list.append(state_codes[0]); expected_scale_list.append(state_scale)
        _assert(torch.equal(output.codes[:, 0, 0], torch.tensor(expected_code_list, dtype=torch.uint8, device=device)),
                'Full chain oracle codes')
        _assert(torch.equal(output.scale_codes[:, 0], torch.tensor(expected_scale_list, dtype=torch.uint8, device=device)),
                'Full chain oracle scales')
        _assert(len(steps) == 2, 'Full chain step reporting')
        comparisons.append({'route': route, 'code_scale_pairs': len(codes) * 255,
                            'independent_sequential_oracle': 'PASS'})
    return {'E4M3_routes_exactly_equal': True, 'E4M3_equality_code_scale_pairs': len(source_codes) * 255,
            'all_three_chains': comparisons}


def _check_mixed_padding_and_identity(device):
    generator = torch.Generator().manual_seed(20261115)
    for source, target, delta in EXPECTED_STEPS:
        valid = finite_codes(source)
        selection = torch.randint(len(valid), (3, 2, 32), generator=generator)
        codes = torch.tensor(valid, dtype=torch.uint8)[selection]
        sign_code = 2 ** sum(LAYOUT[source][:2])
        codes[0, 0] = torch.tensor([0, sign_code] * 16, dtype=torch.uint8)
        codes[:, -1, 15:] = 0  # 47 real values per row, hence 17 padded values.
        scales = torch.tensor([[254, 0], [253, 127], [128, 126]], dtype=torch.uint8)
        src = core.CODECS[source].MXTensor(codes.to(device), scales.to(device), (3, 47))
        result, stats = core.convert_mx(src, source, target)
        wanted_codes, wanted_scales = [], []
        for row in range(3):
            row_codes, row_scales = [], []
            for block in range(2):
                c, s = oracle_block(codes[row, block].tolist(), int(scales[row, block]), source, target, delta)
                row_codes.append(c); row_scales.append(s)
            wanted_codes.append(row_codes); wanted_scales.append(row_scales)
        _assert(torch.equal(result.codes.cpu(), torch.tensor(wanted_codes, dtype=torch.uint8)), 'Mixed code block oracle')
        _assert(torch.equal(result.scale_codes.cpu(), torch.tensor(wanted_scales, dtype=torch.uint8)), 'Mixed scale block oracle')
        _assert(stats['weight_elements'] == 141 and stats['padding_elements'] == 51, 'Padding counts')
    for name in LAYOUT:
        sign = 2 ** sum(LAYOUT[name][:2])
        codes = torch.tensor([0, sign] * 16, dtype=torch.uint8, device=device).reshape(1, 1, 32)
        src = core.CODECS[name].MXTensor(codes, torch.tensor([[254]], dtype=torch.uint8, device=device), (1, 32))
        copy, steps = core.apply_route(src, [name])
        _assert_same_mx(src, copy, 'Direct identity bytes')
        _assert(copy.codes.data_ptr() != src.codes.data_ptr() and copy.scale_codes.data_ptr() != src.scale_codes.data_ptr(),
                'Direct identity aliases source storage')
        _assert(steps == [], 'Direct identity has conversion stages')


def _check_rejections(device):
    count = 0
    cases = [('E4M3', 'E2M3', [127, 255]),
             ('E5M2', 'E3M2', [124, 125, 126, 127, 252, 253, 254, 255]),
             ('E2M3', 'E2M1', [64, 255]), ('E3M2', 'E2M1', [64, 255])]
    for source, target, invalid_codes in cases:
        for value in invalid_codes:
            codes = torch.zeros((1, 1, 32), dtype=torch.uint8, device=device)
            codes[0, 0, 0] = value
            src = core.CODECS[source].MXTensor(codes, torch.tensor([[127]], dtype=torch.uint8, device=device), (1, 1))
            _expect_failure(lambda: core.convert_mx(src, source, target), 'Invalid source code')
            count += 1
    codes = torch.zeros((1, 1, 32), dtype=torch.uint8, device=device)
    scale = torch.tensor([[127]], dtype=torch.uint8, device=device)
    for malformed in [
        core.CODECS['E4M3'].MXTensor(codes.clone(), torch.tensor([[255]], dtype=torch.uint8, device=device), (1, 1)),
        core.CODECS['E4M3'].MXTensor(codes.to(torch.int16), scale.clone(), (1, 1)),
        core.CODECS['E4M3'].MXTensor(codes.clone(), scale.to(torch.int16), (1, 1)),
        core.CODECS['E4M3'].MXTensor(codes.clone(), scale.clone(), (1,)),
        core.CODECS['E4M3'].MXTensor(codes.clone(), scale.clone(), (1, 33)),
    ]:
        _expect_failure(lambda: core.convert_mx(malformed, 'E4M3', 'E2M3'), 'Malformed MX object')
        count += 1
    bad_padding = codes.clone(); bad_padding[0, 0, 31] = 128
    malformed = core.CODECS['E4M3'].MXTensor(bad_padding, scale.clone(), (1, 1))
    _expect_failure(lambda: core.convert_mx(malformed, 'E4M3', 'E2M3'), 'Negative-zero padding')
    count += 1
    good = core.CODECS['E4M3'].MXTensor(codes.clone(), scale.clone(), (1, 1))
    for callback in [lambda: core.convert_mx(good, 'E5M2', 'E3M2'),
                     lambda: core.convert_mx(good, 'E4M3', 'E5M2'),
                     lambda: core.apply_route(good, []),
                     lambda: core.apply_route(good, ['E4M3', 'UNKNOWN']),
                     lambda: core.apply_route(good, ['E5M2', 'E3M2'])]:
        _expect_failure(callback, 'Invalid route or source identity')
        count += 1
    return count


def mapping_rows():
    """Scalar oracle table for every finite code at source block scale 1.

    A row treats the code as the one nonpadding element of a block. Therefore
    a zero target receives canonical scale 1. Values describe this agreed
    conversion; no optimality or accuracy conclusion follows from the table.
    """
    rows = []
    for source, target, delta in EXPECTED_STEPS:
        for code in finite_codes(source):
            target_code = oracle_bits(code, source, target)
            target_exp = 0 if oracle_value(target_code, target) == 0 else delta
            original = _oracle_float(code, source)
            converted = _oracle_float(target_code, target, target_exp)
            se, sm, _ = LAYOUT[source]; te, tm, _ = LAYOUT[target]
            rows.append({'source_format': source, 'target_format': target,
                         'source_code': code, 'source_bits': format(code, f'0{1+se+sm}b'),
                         'target_code': target_code, 'target_bits': format(target_code, f'0{1+te+tm}b'),
                         'source_scale_exponent': 0, 'target_scale_exponent': target_exp,
                         'nominal_scale_exponent_delta': delta,
                         'source_value': original, 'target_value': converted,
                         'absolute_error_to_decoded_source': abs(converted - original),
                         'relative_absolute_error_to_decoded_source': None if original == 0 else abs(converted - original) / abs(original)})
    return rows


def run_tests(device='cpu', report=None):
    report = {} if report is None else report
    report.update(status='RUNNING', scope='exhaustive numerical encoding tests; no dataset or accuracy',
                  device=str(device), torch_version=str(torch.__version__),
                  oracle='independent bit-string slicing and exact Fraction decoding',
                  tests=[])
    started = time.perf_counter()
    expected_ids = [
        'direct_E4M3', 'direct_E5M2', 'direct_E2M3', 'direct_E3M2', 'direct_E2M1',
        'single_E4M3_E2M3', 'single_E2M3_E2M1', 'single_E5M2_E3M2',
        'single_E4M3_E3M2', 'single_E3M2_E2M1',
        'chain_E4M3_E2M3_E2M1', 'chain_E4M3_E3M2_E2M1', 'chain_E5M2_E3M2_E2M1',
    ]
    try:
        _assert([item['variant'] for item in core.VARIANTS] == expected_ids, 'Thirteen variant contract')
        _assert([item['scale_exponent_delta'] for item in core.VARIANTS] == [0]*5 + [6, 0, 11, 4, 2, 6, 6, 13],
                'Variant scale-offset contract')
        _assert(list(core.STEPS.items()) == [((s, t), d) for s, t, d in EXPECTED_STEPS], 'Conversion-step contract')
        for source, target, delta in EXPECTED_STEPS:
            report['tests'].append(_check_step(source, target, delta, device))
        report['chain_checks'] = _check_chains(device)
        _check_mixed_padding_and_identity(device)
        report['mixed_blocks_padding_direct_identity'] = 'PASS'
        report['malformed_inputs_rejected'] = _check_rejections(device)
        report['exhaustive_single_step_code_scale_pairs'] = sum(item['code_scale_pairs'] for item in report['tests'])
        report['scalar_mapping_rows'] = len(mapping_rows())
        report['status'] = 'PASS'
    except BaseException as exc:
        report['status'] = 'FAIL'
        report['error'] = repr(exc)
        raise
    finally:
        report['elapsed_seconds'] = time.perf_counter() - started
    return report


if __name__ == '__main__':
    torch.set_num_threads(2)
    result = run_tests('cpu')
    print(json.dumps(result, indent=2, allow_nan=False))
