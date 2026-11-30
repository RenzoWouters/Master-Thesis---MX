"""Read-only checks and tables for two complete, fresh five-epoch arms.

No torch import is needed here, including when reporting a failed runtime.
The historical reference is labelled explicitly and is not a third new arm.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
from pathlib import Path

FORMATS = ('E4M3', 'E5M2', 'E2M3', 'E3M2', 'E2M1')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_metrics(path):
    with Path(path).open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ('epoch', 'weight_bits', 'activation_bits', 'n', 'correct1', 'correct5'):
            row[key] = int(row[key])
        for key in ('top1_percent', 'top5_percent', 'objective_loss', 'hard_ce', 'loss_weight', 'lr'):
            row[key] = float(row[key])
            require(math.isfinite(row[key]), 'Niet-eindige metric: ' + key)
        require(row['n'] > 0 and 0 <= row['correct1'] <= row['correct5'] <= row['n'],
                'Ongeldige accuracyaantallen.')
        require(abs(row['top1_percent'] - 100 * row['correct1'] / row['n']) < 1e-10,
                'Accuracy wijkt af van teller/noemer.')
    return rows


def write_csv(path, rows):
    require(bool(rows), 'Lege vergelijkingstabel.')
    with Path(path).open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def normalized_config(config):
    result = copy.deepcopy(config)
    result.pop('arm', None)
    result['routes']['E3M2'] = ['ONLY_PERMITTED_DIFFERENCE']
    return result


def audit_pair(out, reference_root):
    """Compare recorded protocol, initial state, RNG streams and sample orders."""
    out, reference_root = Path(out), Path(reference_root)
    reports = {arm: read_json(out / 'arms' / arm / 'report.json') for arm in ('A', 'B')}
    histories = {arm: read_json(out / 'arms' / arm / 'training_history.json') for arm in ('A', 'B')}
    a, b = reports['A'], reports['B']
    checks = {
        'arm_labels_correct': a['arm'] == 'A' and b['arm'] == 'B'
            and a['config']['arm'] == 'A' and b['config']['arm'] == 'B',
        'both_arms_completed': all(r['status'] == 'PASS' and r['completed_epochs'] == 5 for r in reports.values()),
        'same_initialization_state': a['initialization_state_sha256'] == b['initialization_state_sha256'],
        'same_initial_rng': a['initial_rng_sha256'] == b['initial_rng_sha256'],
        'same_protocol_except_E3M2_route': normalized_config(a['config']) == normalized_config(b['config']),
        'same_environment': a['environment'] == b['environment'],
        'same_execution_settings': a['execution_settings'] == b['execution_settings'],
        'same_dataset': a['dataset_selection'] == b['dataset_selection']
            and a['dataset_files']['files'] == b['dataset_files']['files'],
        'same_transforms': a['transforms'] == b['transforms'],
        'same_source': a['source']['workcopy_files_sha256'] == b['source']['workcopy_files_sha256'],
    }
    expected_routes = {
        'E4M3': ['E4M3'], 'E5M2': ['E5M2'], 'E2M3': ['E4M3', 'E2M3'],
        'E3M2': ['E4M3', 'E3M2'], 'E2M1': ['E4M3', 'E2M3', 'E2M1'],
    }
    checks['expected_routes'] = a['config']['routes'] == expected_routes
    expected_routes['E3M2'] = ['E5M2', 'E3M2']
    checks['expected_routes'] &= b['config']['routes'] == expected_routes
    epochs = []
    for arm, history in histories.items():
        require([e['epoch'] for e in history['epochs']] == [1, 2, 3, 4, 5],
                'Onvolledige epochgeschiedenis in arm ' + arm)
        require(history['initialization_state_sha256'] == reports[arm]['initialization_state_sha256']
                and history['initial_rng_sha256'] == reports[arm]['initial_rng_sha256'],
                'Initialisatiebewijs verschilt tussen rapport en geschiedenis.')
        for record in history['epochs']:
            for phase in ('train', 'test'):
                relative = f'{phase}_order_epoch_{record["epoch"]:05d}.npy'
                path = out / 'arms' / arm / relative
                require(hashlib.sha256(path.read_bytes()).hexdigest() == record['artifact_hashes'][relative],
                        'Bewaarde datasetvolgorde wijkt af van epochbewijs: ' + arm + '/' + relative)
    for ea, eb in zip(histories['A']['epochs'], histories['B']['epochs']):
        epochs.append({'epoch': ea['epoch'],
            'train_order_match': ea['train_coverage']['order_sha256'] == eb['train_coverage']['order_sha256'],
            'test_order_match': ea['test_coverage']['order_sha256'] == eb['test_coverage']['order_sha256'],
            'rng_start_match': ea['rng_start_sha256'] == eb['rng_start_sha256'],
            'rng_end_match': ea['rng_end_sha256'] == eb['rng_end_sha256']})
    checks['same_train_test_orders'] = all(e['train_order_match'] and e['test_order_match'] for e in epochs)
    checks['same_epoch_rng_states'] = all(e['rng_start_match'] and e['rng_end_match'] for e in epochs)
    metrics = {arm: read_metrics(out / 'arms' / arm / 'metrics.csv') for arm in ('A', 'B')}
    expected_keys = {(e, phase, f) for e in range(1, 6) for phase in ('train', 'test') for f in FORMATS}
    for arm, rows in metrics.items():
        require(len(rows) == 50 and {(r['epoch'], r['phase'], r['weight_format']) for r in rows} == expected_keys,
                'Dubbele of ontbrekende metrics in arm ' + arm)
        require(all(r['n'] == reports[arm]['config'][r['phase'] + '_examples'] for r in rows),
                'Verkeerde metricnoemer in arm ' + arm)
    combined = [{'arm': arm, **row} for arm in ('A', 'B') for row in metrics[arm]]
    write_csv(out / 'paired_metrics.csv', combined)

    reference_report = read_json(reference_root / 'report.json')
    reference_history = read_json(reference_root / 'training_history.json')
    reference_metrics = read_metrics(reference_root / 'metrics.csv')
    require(reference_report['status'] == 'PASS' and reference_report['completed_epochs'] == 5,
            'Historische directe referentie is niet volledig.')
    reference_by_format = {r['weight_format']: r for r in reference_metrics if r['epoch'] == 5 and r['phase'] == 'test'}
    require(set(reference_by_format) == set(FORMATS), 'Historische epoch5-referentie onvolledig.')
    endpoint = {arm: {r['weight_format']: r for r in rows if r['epoch'] == 5 and r['phase'] == 'test'}
                for arm, rows in metrics.items()}
    comparison = []
    # A tiny developer fixture deliberately has a different data size. It may
    # exercise pairing/export without pretending its scores are comparable to SVHN.
    historical_denominators_match = all(endpoint[arm][f]['n'] == reference_by_format[f]['n']
        for arm in ('A', 'B') for f in FORMATS)
    if historical_denominators_match:
        for f in FORMATS:
            ra, rb, rr = endpoint['A'][f], endpoint['B'][f], reference_by_format[f]
            comparison.append({'weight_format': f, 'epoch': 5, 'n': ra['n'],
                'direct5_correct1': rr['correct1'], 'direct5_top1_percent': rr['top1_percent'],
                'A_correct1': ra['correct1'], 'A_top1_percent': ra['top1_percent'],
                'B_correct1': rb['correct1'], 'B_top1_percent': rb['top1_percent'],
                'A_minus_direct5_pp': ra['top1_percent'] - rr['top1_percent'],
                'B_minus_direct5_pp': rb['top1_percent'] - rr['top1_percent'],
                'B_minus_A_pp': rb['top1_percent'] - ra['top1_percent']})
        write_csv(out / 'pair_comparison.csv', comparison)
    else:
        require(all(r.get('synthetic_fixture_only') for r in reports.values()),
                'Gebruikersrun en historische SVHN-referentie hebben verschillende noemers.')
    historical = {
        'role': 'historical direct five-format reference; not a third new training arm',
        'same_initialization_state': reference_report['initialization_state_sha256'] == a['initialization_state_sha256'],
        'same_environment': reference_report['environment'] == a['environment'],
        'same_execution_settings': reference_report['execution_settings'] == a['execution_settings'],
        'same_dataset_selection': reference_report['dataset_selection'] == a['dataset_selection'],
        'same_transforms': reference_report['transforms'] == a['transforms'],
        'same_accuracy_denominators': historical_denominators_match,
        'same_train_test_orders': all(
            old['train_coverage']['order_sha256'] == new['train_coverage']['order_sha256']
            and old['test_coverage']['order_sha256'] == new['test_coverage']['order_sha256']
            for old, new in zip(reference_history['epochs'], histories['A']['epochs'])),
        'note': 'Historical differences are displayed and do not invalidate the controlled A/B pairing.',
    }
    return {'schema': 'mx-five-truncation-pilot5-pair-v1',
            'status': 'PASS' if all(checks.values()) else 'FAIL',
            'arms': {arm: {'status': report['status'], 'completed_epochs': report['completed_epochs'],
                          'initialization_state_sha256': report['initialization_state_sha256'],
                          'initial_rng_sha256': report['initial_rng_sha256']}
                     for arm, report in reports.items()},
            'checks': checks, 'epoch_pairs': epochs, 'historical_reference_compatibility': historical,
            'comparison': comparison,
            'limitations': ['One seed, five epochs; pilot evidence only.',
                            'Same RNG streams do not guarantee bit-identical CUDA numerical results.',
                            'Only E3M2 routing is changed directly; shared gradients can affect all five formats.']}
