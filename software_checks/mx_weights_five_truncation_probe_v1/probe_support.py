"""Frozen, source-verified models for the thirteen post-hoc evaluations.

The conversion path receives only original MX codes/scales. The checkpoint
master is used to verify the direct exports and to measure numerical error.
No optimizer, training pass, or BatchNorm calibration is performed here.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import joint_adapter as adapter
import truncation_core as truncation

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / 'source_inputs'
E4_CHAIN_A = 'chain_E4M3_E2M3_E2M1'
E4_CHAIN_B = 'chain_E4M3_E3M2_E2M1'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


def write_csv(path, rows):
    require(bool(rows), 'Geen diagnostische rijen: ' + str(path))
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def model_state_sha256(model):
    """All tensor values, including unused BN banks, compared bit for bit."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        tensor = tensor.detach().cpu().contiguous()
        digest.update(name.encode('utf-8'))
        digest.update(str(tensor.dtype).encode('ascii'))
        digest.update(str(tuple(tensor.shape)).encode('ascii'))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def verify_inputs():
    metadata = json.loads((ROOT / 'SOURCE_INPUTS.json').read_text(encoding='utf-8'))
    require(metadata['source_epoch'] == 100, 'Bron is niet epoch100.')
    expected = metadata['files']
    require(len(expected) == 13, 'Onvolledige bronselectie.')
    for name, info in expected.items():
        path = INPUTS / name
        require(path.is_file() and path.stat().st_size == info['bytes']
                and sha256(path) == info['sha256'], 'Bronbestand gewijzigd: ' + name)
    return metadata


def _same_tensors(first, second):
    return set(first) == set(second) and all(
        first[key].dtype == second[key].dtype
        and first[key].shape == second[key].shape
        and torch.equal(first[key].detach().cpu(), second[key].detach().cpu())
        for key in first)


def _same_mx(first, second):
    return (tuple(first.shape) == tuple(second.shape)
            and torch.equal(first.codes, second.codes)
            and torch.equal(first.scale_codes, second.scale_codes)
            and torch.equal(first.decode(), second.decode()))


def _tensor_bytes(state):
    return sum(value.numel() * value.element_size() for value in state.values())


def _errors(value, reference):
    difference = value.double() - reference.double()
    mse = float(difference.square().mean())
    energy = float(reference.double().square().mean())
    return {'mae': float(difference.abs().mean()), 'rmse': math.sqrt(mse),
            'nmse': mse / energy if energy else (0.0 if mse == 0 else None),
            'max_abs_error': float(difference.abs().max())}


def _valid_codes(mx):
    columns = math.prod(mx.shape[1:])
    return mx.codes.reshape(mx.shape[0], -1)[:, :columns]


def _build_frozen(modules, state, encoded_layers, target, device):
    original = modules.models.svhnq([1, 2, 4, 8, 32], expand=2).to(device)
    model = adapter.adapt_copy(original)
    model.load_state_dict(state, strict=True)
    for name in adapter.TARGET_LAYERS:
        parent, child = name.rsplit('.', 1)
        original_layer = model.get_submodule(name)
        encoded = encoded_layers[name]
        require(tuple(encoded.shape) == tuple(original_layer.weight.shape),
                'Onjuiste vorm bij ' + name)
        require(bool(torch.isfinite(encoded.decode()).all()),
                'Niet-eindig gedecodeerd modelgewicht: ' + name)
        setattr(model.get_submodule(parent), child,
                adapter.original_adapter.FrozenMXConv(original_layer, encoded))
    adapter.select_mode(model, target)
    model = model.to(device).eval().requires_grad_(False)
    require(all(not p.requires_grad for p in model.parameters()), 'Onbevroren parameter.')
    require(not any(isinstance(m, adapter.JointMXQuantizer) for m in model.modules()),
            'Post-hocmodel bevat een actieve masterkwantisator.')
    require(all(not m.training for m in model.modules()), 'Een submodule staat in trainmodus.')
    return model


@torch.no_grad()
def prepare_models(modules, device, out, log):
    out = Path(out)
    metadata = verify_inputs()
    source_report = json.loads((INPUTS / 'report.json').read_text(encoding='utf-8'))
    require(source_report['status'] == 'PASS' and source_report['completed_epochs'] == 100
            and source_report['full_training_completed'] is True
            and source_report['optimizer_steps'] == 57300,
            'Brontraining bevestigt geen voltooid epoch100.')
    require(source_report['config']['truncation'] is False
            and source_report['config']['activation_bits'] == 32
            and source_report['config']['mx_block_size'] == 32,
            'Bronprotocol wijkt af.')
    checkpoint = torch.load(INPUTS / 'checkpoints/epoch_00100.pt',
                            map_location='cpu', weights_only=True)
    require(checkpoint['completed_epoch'] == 100 and checkpoint['next_epoch'] == 101
            and checkpoint['optimizer_steps'] == 57300
            and checkpoint['boundary'] == 'epoch_complete_after_validation_and_scheduler',
            'Broncheckpoint heeft een onjuiste epochgrens.')
    require(checkpoint['contract']['config'] == source_report['config'],
            'Checkpointcontract en bronrapport verschillen.')
    state = checkpoint['model']
    require(all(bool(torch.isfinite(value).all()) for value in state.values()),
            'Niet-eindige modelstaat in broncheckpoint.')
    original = modules.models.svhnq([1, 2, 4, 8, 32], expand=2).to(device)
    online = adapter.adapt_copy(original)
    online.load_state_dict(state, strict=True)
    online.eval().requires_grad_(False)
    excluded = {name + '.weight' for name in adapter.TARGET_LAYERS}
    auxiliary = {key: value for key, value in state.items() if key not in excluded}
    effective = {name: adapter.effective_reference_weight(
        online.get_submodule(name).weight.detach()).clone() for name in adapter.TARGET_LAYERS}
    direct, direct_checks = {}, []
    for fmt in adapter.MODES:
        payload = torch.load(INPUTS / 'exports' / f'epoch00100_{fmt}.pt',
                             map_location='cpu', weights_only=True)
        require(payload['schema'] == 'mx-five-direct-single-mode-export-v1'
                and payload['weight_format'] == fmt and payload['bn_bank_key'] == fmt
                and payload['mx_format'] == adapter.FORMATS[fmt]
                and payload['truncation'] is False and payload['activation_bits'] == 32
                and payload['weight_preprocess'] == 'original_G(W)',
                'Verkeerde directe exportmetadata: ' + fmt)
        require(tuple(payload['mx_layers']) == adapter.TARGET_LAYERS,
                'Onjuiste MX-laagselectie in export: ' + fmt)
        require(_same_tensors(payload['auxiliary_fp32_state'], auxiliary),
                'Auxiliaire exportstaat verschilt van checkpoint: ' + fmt)
        codec = adapter.codec(fmt)
        direct[fmt] = {}
        for layer in adapter.TARGET_LAYERS:
            mx = codec.MXTensor.from_payload(payload['mx_layers'][layer], device)
            from_master = codec.encode_tensor(effective[layer])
            require(_same_mx(mx, from_master),
                    'Directe export verschilt van originele masterkwantisatie: ' + fmt + '/' + layer)
            require(bool(torch.isfinite(mx.decode()).all()), 'Niet-eindige directe brongewichten.')
            direct[fmt][layer] = mx
            direct_checks.append({'weight_format': fmt, 'layer': layer,
                                  'codes_exact': True, 'scales_exact': True,
                                  'decoded_weights_exact': True})
    reference_metrics = {}
    with (INPUTS / 'metrics_epoch_00100.csv').open(encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            if row['phase'] == 'test':
                require(row['epoch'] == '100' and int(row['n']) == 26032,
                        'Onjuist direct referentie-eindpunt.')
                require(row['weight_format'] not in reference_metrics, 'Dubbele directe referentierij.')
                reference_metrics[row['weight_format']] = row
    require(set(reference_metrics) == set(adapter.MODES), 'Onvolledige directe referentiemetingen.')
    with np.load(INPUTS / 'test_predictions_epoch_00100.npz', allow_pickle=False) as archive:
        predictions = {key: archive[key].copy() for key in archive.files}
    require(set(predictions) == set(adapter.MODES) | {'labels', 'sample_indices'},
            'Onverwachte referentievoorspellingsvelden.')
    require(all(value.shape == (26032,) for value in predictions.values()),
            'Onvolledige referentievoorspellingen.')
    require(np.array_equal(predictions['sample_indices'], np.arange(26032)),
            'Onjuiste voorbeeldvolgorde van de bron.')
    for fmt in adapter.MODES:
        row = reference_metrics[fmt]
        correct = int((predictions[fmt] == predictions['labels']).sum())
        require(correct == int(row['correct1'])
                and math.isclose(100.0 * correct / 26032, float(row['top1_percent']), abs_tol=1e-10),
                'Bronvoorspellingen en bronaccuracy verschillen: ' + fmt)
    models, converted, diagnostics, steps, storage = {}, {}, [], [], []
    for definition in truncation.VARIANTS:
        vid = definition['variant']
        source, target = definition['source_format'], definition['target_format']
        route = definition['route']
        route_label = ' → '.join(route)
        converted[vid] = {}
        element_count = blocks_count = padded_count = 0
        for layer in adapter.TARGET_LAYERS:
            source_mx = direct[source][layer]
            before = (source_mx.codes.clone(), source_mx.scale_codes.clone())
            mx, operations = truncation.apply_route(source_mx, route)
            require(torch.equal(before[0], source_mx.codes)
                    and torch.equal(before[1], source_mx.scale_codes),
                    'Truncatie wijzigde de ruwe broncodes: ' + vid)
            require(bool(torch.isfinite(mx.decode()).all()), 'Niet-eindige doelgewichten: ' + vid)
            # Round-trip packed storage, not only the decoded execution buffer.
            reconstructed = adapter.codec(target).MXTensor.from_payload(mx.payload(), device)
            require(_same_mx(mx, reconstructed), 'Doel-packingroundtrip mislukt: ' + vid)
            converted[vid][layer] = mx
            for index, operation in enumerate(operations, 1):
                steps.append({'variant': vid, 'group': definition['group'], 'layer': layer,
                              'step': index, **operation})
            weights = mx.decode()
            direct_target = direct[target][layer]
            zero_count = int((weights == 0).sum())
            row = {'variant': vid, 'group': definition['group'], 'source_format': source,
                   'target_format': target, 'route': route_label, 'layer': layer,
                   'n': weights.numel(), 'zero_count': zero_count,
                   'zero_percent': 100.0 * zero_count / weights.numel()}
            for prefix, comparison in [('source', source_mx.decode()),
                                       ('direct', direct_target.decode()),
                                       ('effective', effective[layer])]:
                row.update({prefix + '_' + key: value for key, value in _errors(weights, comparison).items()})
            row['direct_code_mismatch_count'] = int((_valid_codes(mx) != _valid_codes(direct_target)).sum())
            row['direct_scale_mismatch_blocks'] = int((mx.scale_codes != direct_target.scale_codes).sum())
            diagnostics.append(row)
            element_count += weights.numel()
            blocks_count += mx.scale_codes.numel()
            padded_count += mx.codes.numel()
        models[vid] = _build_frozen(modules, state, converted[vid], target, device)
        bits = adapter.BITS[target]
        element_bytes = padded_count * bits // 8
        root_bytes = padded_count * adapter.BITS[source] // 8 + blocks_count
        aux_bytes = _tensor_bytes(auxiliary)
        storage.append({'variant': vid, 'group': definition['group'], 'source_format': source,
                        'target_format': target, 'route': route_label,
                        'n_weights': element_count, 'blocks': blocks_count, 'padded_slots': padded_count,
                        'element_bits': bits, 'mx_element_bytes': element_bytes,
                        'mx_scale_bytes': blocks_count, 'mx_payload_bytes': element_bytes + blocks_count,
                        'auxiliary_state_bytes': aux_bytes,
                        'conceptual_total_bytes': element_bytes + blocks_count + aux_bytes,
                        'source_root_mx_payload_bytes': root_bytes,
                        'scale_exponent_delta': definition['scale_exponent_delta'],
                        'hardware_area_or_energy_measured': False})
    require(len(models) == 13, 'De proef moet dertien afzonderlijke modellen evalueren.')
    equality_rows = []
    for layer in adapter.TARGET_LAYERS:
        first, second = converted[E4_CHAIN_A][layer], converted[E4_CHAIN_B][layer]
        equal = _same_mx(first, second)
        require(equal, 'E4M3-ketens leveren andere codes, schalen of gewichten: ' + layer)
        equality_rows.append({'layer': layer, 'codes_equal': True,
                              'scales_equal': True, 'decoded_weights_equal': True})
    equivalence = {'status': 'PASS', 'first_variant': E4_CHAIN_A, 'second_variant': E4_CHAIN_B,
                   'scope': 'Both complete E4M3 chains are generated independently; all six layers compared.',
                   'both_variants_evaluated_separately': True, 'layers': equality_rows,
                   'independent_research_replications': False}
    integrity = {'status': 'PASS', 'source_run_id': metadata['source_run_id'], 'epoch': 100,
                 'source_feedback_sha256': metadata['source_feedback_sha256'],
                 'source_files_verified': len(metadata['files']), 'checkpoint_optimizer_steps': 57300,
                 'direct_exports_verified': direct_checks, 'original_direct_predictions_recounted': 130160,
                 'truncation_inputs': 'Original source MX codes and E8M0 scales only; no FP32 re-encoding.',
                 'target_BN_banks_frozen': True, 'training_performed': False,
                 'source_fp32_master_use': 'direct-export verification and numerical error diagnostics only'}
    write_csv(out / 'weight_diagnostics.csv', diagnostics)
    write_csv(out / 'conversion_steps.csv', steps)
    write_csv(out / 'storage.csv', storage)
    write_json(out / 'path_equivalence.json', equivalence)
    write_json(out / 'source_validation.json', integrity)
    log('BRON PASS: epoch100-checkpoint, vijf oorspronkelijke exports en referentievoorspellingen gecontroleerd.')
    log('PADEN PASS: beide E4M3-ketens zijn afzonderlijk gemaakt en hebben exact gelijke E2M1-gewichten.')
    ctx = SimpleNamespace(models=models, variants=truncation.VARIANTS,
                          source_report=source_report, source_integrity=integrity,
                          reference_predictions=predictions, reference_metrics=reference_metrics,
                          numeric_diagnostics_rows=diagnostics, storage_rows=storage,
                          conversion_rows=steps, path_equivalence=equivalence,
                          encoded_variants=converted, source_encoded=direct, online_model=online,
                          source_inputs_metadata=metadata,
                          model_state_sha256={key: model_state_sha256(model) for key, model in models.items()})
    return ctx


@torch.inference_mode()
def check_models(ctx, device, log):
    generator = torch.Generator(device='cpu').manual_seed(20261115)
    probes = [torch.randn(2, 3, 40, 40, generator=generator).to(device),
              torch.zeros(1, 3, 40, 40, device=device)]
    before = {key: model_state_sha256(model) for key, model in ctx.models.items()}
    online_before = model_state_sha256(ctx.online_model)
    baseline_diffs, chain_maximum = {}, 0.0
    for probe in probes:
        logits = {}
        for definition in ctx.variants:
            vid, target = definition['variant'], definition['target_format']
            model = ctx.models[vid]
            require(all(not module.training for module in model.modules()), 'Niet alle modules staan in eval.')
            require(all(not parameter.requires_grad for parameter in model.parameters()), 'Trainbare parameter aanwezig.')
            for name in adapter.BN_LAYERS:
                require(model.get_submodule(name).weight_format == target, 'Verkeerde doel-BN-bank: ' + vid)
            logits[vid] = model(probe)
            require(tuple(logits[vid].shape) == (len(probe), 10)
                    and bool(torch.isfinite(logits[vid]).all()), 'Ongeldige synthetische logits: ' + vid)
            if definition['group'] == 'direct':
                adapter.select_mode(ctx.online_model, target)
                expected = ctx.online_model(probe)
                difference = float((expected - logits[vid]).abs().max())
                baseline_diffs[target] = max(baseline_diffs.get(target, 0.0), difference)
                require(torch.allclose(expected, logits[vid], atol=1e-6, rtol=1e-5),
                        'Directe frozen-exportlogits verschillen van het oorspronkelijke model: ' + target)
        first, second = logits[E4_CHAIN_A], logits[E4_CHAIN_B]
        chain_maximum = max(chain_maximum, float((first - second).abs().max()))
        require(torch.allclose(first, second, atol=1e-6, rtol=1e-5)
                and torch.equal(first.argmax(1), second.argmax(1)),
                'Synthetische voorspellingen van de E4M3-ketens verschillen.')
    require(all(model_state_sha256(ctx.models[key]) == digest for key, digest in before.items()),
            'Model- of BN-staat wijzigde tijdens de synthetische controle.')
    require(model_state_sha256(ctx.online_model) == online_before,
            'De oorspronkelijke modelstaat wijzigde tijdens de synthetische controle.')
    result = {'status': 'PASS', 'variants_checked': 13, 'synthetic_examples_per_variant': 3,
              'direct_logits_vs_original_max_abs_difference': baseline_diffs,
              'E4_chain_max_abs_logit_difference': chain_maximum,
              'all_models_and_BN_unchanged': True, 'target_BN_banks_checked': True,
              'svhn_accuracy_measured': False}
    log('MODEL PASS: dertien bevroren varianten, doel-BN-banken en synthetische logits gecontroleerd.')
    return result


def verify_source_unchanged(ctx):
    metadata = verify_inputs()
    require(metadata == ctx.source_inputs_metadata, 'Bronidentiteit wijzigde tijdens de uitvoering.')
    changed = [key for key, model in ctx.models.items()
               if model_state_sha256(model) != ctx.model_state_sha256[key]]
    require(not changed, 'Model-/BN-staat gewijzigd: ' + ', '.join(changed))
    return {'status': 'PASS', 'source_inputs_unchanged': True,
            'frozen_models_unchanged': True, 'variants_checked': len(ctx.models)}
