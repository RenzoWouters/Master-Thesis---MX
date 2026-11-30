"""Offline comparison checks; metadata fixtures and optional real tiny runs.

This never runs training and never changes the supplied run folders. The
optional --fixture-root points to explicitly synthetic CPU runner evidence.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pair_support as p
import run_train as runner


def expect_failure(call, fragment):
    try:
        call()
    except (RuntimeError, ValueError, KeyError) as error:
        assert fragment in str(error), str(error)
    else:
        raise AssertionError('Invalid comparison input accepted: ' + fragment)


def write_candidate(folder, arm, status='PASS', epochs=100):
    folder.mkdir(parents=True)
    value = {'package': p.PACKAGE, 'command': 'train', 'arm': arm, 'config': runner.config(arm),
             'status': status, 'completed_epochs': epochs, 'full_training_completed': epochs == 100,
             'optimizer_steps': 57300}
    p.write_json(folder / 'report.json', value)
    return value


def source_digests(folder):
    return {x.relative_to(folder).as_posix(): p.sha256(x)
            for x in sorted(folder.rglob('*')) if x.is_file() and '__pycache__' not in x.parts}


def npy(path, values):
    text = repr({'descr': '<i4', 'fortran_order': False, 'shape': (len(values),)})
    header = text.encode('ascii')
    header += b' ' * ((16 - (10 + len(header) + 1) % 16) % 16) + b'\n'
    payload = struct.pack('<' + 'i' * len(values), *values)
    path.write_bytes(b'\x93NUMPY\x01\x00' + struct.pack('<H', len(header)) + header + payload)
    return {'n': len(values), 'complete_once': True, 'order_sha256': hashlib.sha256(payload).hexdigest()}


def run_units(work):
    checks = {}
    runs = work / 'runs'
    a, b = runs / 'one_A', runs / 'one_B'
    ra = write_candidate(a, 'A')
    write_candidate(b, 'B')
    options = SimpleNamespace(output_root=runs, run_a=None, run_b=None)
    before = source_digests(runs)
    selected = p.select_runs(options)
    assert selected == {'A': a.resolve(), 'B': b.resolve()}
    assert source_digests(runs) == before
    checks['unique_complete_A_B_selection_without_mutation'] = True
    expect_failure(lambda: p.select_runs(SimpleNamespace(output_root=runs, run_a=b, run_b=a)),
                   'geen geslaagde volledige training A')
    checks['reversed_arm_arguments_rejected'] = True
    write_candidate(runs / 'second_A', 'A')
    expect_failure(lambda: p.select_runs(options), 'gevonden: 2')
    explicit = p.select_runs(SimpleNamespace(output_root=runs, run_a=a, run_b=b))
    assert explicit['A'] == a.resolve()
    checks['ambiguous_discovery_requires_explicit_selection'] = True
    incomplete = work / 'incomplete'
    write_candidate(incomplete / 'partial_A', 'A', status='STOPPED_AT_EPOCH_BOUNDARY', epochs=40)
    write_candidate(incomplete / 'full_B', 'B')
    expect_failure(lambda: p.select_runs(SimpleNamespace(output_root=incomplete, run_a=None, run_b=None)),
                   'gevonden: 0')
    checks['partial_and_missing_arms_rejected'] = True

    altered = copy.deepcopy(ra)
    altered['config']['teacher_formats']['E3M2'] = ['E4M3']
    assert p.normalized_config(altered['config']) != p.normalized_config(ra['config'])
    expect_failure(lambda: p.validate_protocol(altered, 'A'), 'trainingsprotocol wijkt af')
    checks['changed_teacher_not_ignored'] = True
    altered = copy.deepcopy(ra)
    altered['config']['planned_epochs'] = 5
    expect_failure(lambda: p.validate_protocol(altered, 'A'), 'trainingsprotocol wijkt af')
    checks['pilot_config_cannot_enter_hundred_epoch_comparison'] = True
    altered = copy.deepcopy(ra)
    altered['synthetic_fixture_only'] = True
    expect_failure(lambda: p.validate_protocol(altered, 'A'), 'geen onderzoeksruns')
    checks['synthetic_data_rejected_by_public_protocol_guard'] = True

    order_path = work / 'order.npy'
    coverage = npy(order_path, [2, 0, 3, 1])
    p.read_order(order_path, coverage, 4, 'train')
    expect_failure(lambda: p.read_order(order_path, coverage, 4, 'test'), 'Testvolgorde is niet vast')
    coverage = npy(order_path, [0, 1, 1, 3])
    expect_failure(lambda: p.read_order(order_path, coverage, 4, 'train'), 'Ontbrekende of dubbele')
    coverage = npy(order_path, [0, 1, 2, 3])
    p.read_order(order_path, coverage, 4, 'test')
    wrong = dict(coverage, order_sha256='0' * 64)
    expect_failure(lambda: p.read_order(order_path, wrong, 4, 'test'), 'datasetvolgorde verschilt')
    checks['actual_NPY_indices_coverage_order_and_digest_checked_without_NumPy'] = True

    saved_view = work / 'saved_notebook'
    saved_view.mkdir()
    for name in ('report.json', 'training_history.json', 'metrics.csv', p.RESULT_NOTEBOOK):
        (saved_view / name).write_text('original ' + name)
    def file_info(name):
        path = saved_view / name
        return {'sha256': p.sha256(path), 'bytes': path.stat().st_size}
    manifest = {name: file_info(name) for name in ('report.json', 'training_history.json', 'metrics.csv', p.RESULT_NOTEBOOK)}
    (saved_view / p.RESULT_NOTEBOOK).write_text('saved executed notebook outputs')
    notes = p.validate_feedback_files(saved_view, manifest, file_info, 'A')
    assert notes[p.RESULT_NOTEBOOK]['status'] == 'changed'
    assert notes[p.RESULT_NOTEBOOK]['original_manifest_info'] == manifest[p.RESULT_NOTEBOOK]
    (saved_view / p.RESULT_NOTEBOOK).unlink()
    assert p.validate_feedback_files(saved_view, manifest, file_info, 'A')[p.RESULT_NOTEBOOK]['status'] == 'missing'
    (saved_view / 'metrics.csv').write_text('modified research measurements')
    expect_failure(lambda: p.validate_feedback_files(saved_view, manifest, file_info, 'A'), 'Bronfeedbackbestand wijkt af')
    checks['saved_or_removed_result_notebook_tolerated_with_recorded_hashes_but_changed_metrics_rejected'] = True

    ref_root = ROOT / 'reference_direct100'
    ref_before = source_digests(ref_root)
    assert len(p.validate_reference(ref_root)['metrics']) == 1000
    bad_ref = work / 'wrong_reference'
    shutil.copytree(ref_root, bad_ref)
    manifest = p.read_json(bad_ref / 'REFERENCE_MANIFEST.json')
    manifest['source_epoch'] = 5
    (bad_ref / 'REFERENCE_MANIFEST.json').write_text(json.dumps(manifest))
    expect_failure(lambda: p.validate_reference(bad_ref), 'honderd-epochreferentie')
    assert source_digests(ref_root) == ref_before
    checks['direct100_verified_and_direct5_reference_rejected_without_source_change'] = True
    assert 'torch' not in sys.modules and 'numpy' not in sys.modules
    checks['offline_comparison_imports_no_torch_NumPy_or_CUDA_runtime'] = True
    return checks


def run_actual_fixtures(root, work):
    source_a, source_b = root / 'arms/A', root / 'arms/B'
    before = {arm: source_digests(folder) for arm, folder in [('A', source_a), ('B', source_b)]}
    pair, sources = p.audit_runs(source_a, source_b, allow_synthetic=True)
    assert pair['status'] == 'PASS', pair['checks']
    assert pair['synthetic_fixture_only'] is True and pair['comparison'] == []
    assert not pair['historical_reference_compatibility']['same_accuracy_denominators']
    assert len(pair['epoch_pairs']) == 100
    assert len(sources['A']['metrics']) == len(sources['B']['metrics']) == 1000
    out = work / 'compact_comparison'
    out.mkdir()
    evidence = p.copy_compact_sources(sources, out)
    for arm in ('A', 'B'):
        assert len(list((out / 'arms' / arm / 'checkpoints').glob('*.pt'))) == 1
        assert (out / 'arms' / arm / 'checkpoints/epoch_00100.pt').is_file()
        assert len(list((out / 'arms' / arm / 'exports').glob('*.pt'))) == 5
        assert len(list((out / 'arms' / arm).glob('test_predictions_epoch_*.npz'))) == 100
        assert len(list((out / 'arms' / arm).glob('*_order_epoch_*.npy'))) == 200
        assert not list((out / 'arms' / arm).glob('*_batches_epoch_*.jsonl'))
        assert not list((out / 'arms' / arm).rglob('feedback_bundle.zip'))
        assert 'checkpoints/epoch_00099.pt' in evidence['arms'][arm]['omitted_files']
        assert 'train_batches_epoch_00100.jsonl' in evidence['arms'][arm]['omitted_files']
        assert before[arm] == source_digests(root / 'arms' / arm)
    expect_failure(lambda: p.select_runs(SimpleNamespace(output_root=root / 'arms', run_a=source_a, run_b=source_b)),
                   'geen geslaagde volledige training A')
    return {'actual_two_hundred_epoch_synthetic_histories_pass_all_pair_checks': True,
            'four_hundred_actual_order_files_and_all_epoch_artifacts_checked': True,
            'synthetic_scores_never_compared_with_real_SVHN_reference': True,
            'compact_copy_keeps_predictions_orders_final_checkpoints_and_ten_exports': True,
            'exact_omission_hashes_recorded_without_nested_ZIPs': True,
            'all_original_source_file_bytes_unchanged': True,
            'actual_synthetic_fixtures_rejected_by_public_selection': True,
            'pair_checks': pair['checks'],
            'compact_file_counts': {arm: len(item['copied_files']) for arm, item in evidence['arms'].items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixture-root', type=Path)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    work = Path(tempfile.mkdtemp(prefix='mx_truncation100_comparison_'))
    report = {'status': 'RUNNING', 'scope': 'offline metadata tests and optional synthetic CPU evidence; no SVHN accuracy',
              'temporary_output_root': str(work), 'unit_checks': run_units(work)}
    if args.fixture_root:
        report['actual_fixture_checks'] = run_actual_fixtures(args.fixture_root, work)
    report['status'] = 'PASS'
    target = args.report or work / 'comparison_report.json'
    p.write_json(target, report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    print(target, flush=True)


if __name__ == '__main__':
    main()
