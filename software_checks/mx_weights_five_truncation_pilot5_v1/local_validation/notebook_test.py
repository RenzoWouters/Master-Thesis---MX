"""Independent notebook execution fixtures; these are not SVHN measurements."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('notebook_support_under_test', ROOT / 'notebook_support.py')
n = importlib.util.module_from_spec(spec)
spec.loader.exec_module(n)


def digest_tree(folder):
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob('*') if p.is_file()}


def create_fixture(folder, complete=True, status='PASS', pair_status='PASS', command='train'):
    folder.mkdir()
    report = {'package': n.PACKAGE, 'command': command, 'status': status, 'synthetic_fixture_only': True}
    (folder / 'report.json').write_text(json.dumps(report), encoding='utf-8')
    if command == 'train':
        keys = ('both_arms_completed', 'expected_routes', 'same_initialization_state', 'same_initial_rng', 'same_protocol_except_E3M2_route',
                'same_environment', 'same_execution_settings', 'same_dataset', 'same_transforms',
                'same_source', 'same_train_test_orders', 'same_epoch_rng_states')
        pair = {'status': pair_status, 'checks': {key: True for key in keys},
                'historical_reference_compatibility': {
                    'same_initialization_state': True, 'same_environment': False,
                    'same_execution_settings': True, 'same_dataset_selection': True,
                    'same_transforms': True, 'same_accuracy_denominators': True,
                    'same_train_test_orders': True}}
        (folder / 'paired_report.json').write_text(json.dumps(pair), encoding='utf-8')
        for arm, delta in [('A', 37), ('B', 113)]:
            if not complete and arm == 'B':
                continue
            out = folder / 'arms' / arm
            out.mkdir(parents=True)
            frame = pd.read_csv(ROOT / 'reference_direct5' / 'metrics.csv')
            if not complete:
                frame = frame[frame.epoch <= 3].copy()
            frame['correct1'] -= delta
            frame['top1_percent'] = 100.0 * frame['correct1'] / frame['n']
            frame.to_csv(out / 'metrics.csv', index=False)
            (out / 'report.json').write_text(json.dumps({'status': 'PASS' if complete else 'FAIL',
                'completed_epochs': 5 if complete else 3, 'synthetic_fixture_only': True}), encoding='utf-8')
            history = json.loads((ROOT / 'reference_direct5' / 'training_history.json').read_text())
            if not complete:
                history['epochs'] = history['epochs'][:3]
            (out / 'training_history.json').write_text(json.dumps(history), encoding='utf-8')
    n.write_notebook(folder)
    return folder


def execute(folder, export=False):
    book = json.loads((folder / n.NOTEBOOK_NAME).read_text())
    namespace = {'__name__': '__notebook_fixture__'}
    plt.show = lambda: None
    with contextlib.redirect_stdout(io.StringIO()):
        for index, cell in enumerate(book['cells']):
            if cell['cell_type'] == 'code':
                source = ''.join(cell['source'])
                if export:
                    source = source.replace('EXPORT_FIGURES = False', 'EXPORT_FIGURES = True')
                exec(compile(source, f'notebook_cell_{index}', 'exec'), namespace)
    return namespace


def expect_error(folder, fragment):
    try:
        execute(folder)
    except ValueError as error:
        if fragment not in str(error):
            raise
        return
    raise AssertionError('Expected notebook validation error: ' + fragment)


def main():
    checks = {}
    original = digest_tree(ROOT / 'reference_direct5')
    with tempfile.TemporaryDirectory(prefix='truncation_notebook_') as directory:
        temp = Path(directory)
        full = create_fixture(temp / 'complete')
        ns = execute(full, export=True)
        assert ns['primary_ready'] and len(ns['endpoint']) == 15 and len(ns['comparison']) == 5
        result = ns['comparison'].set_index('Formaat')
        assert all(abs(result['A − direct (pp)'] + 100 * 37 / 26032) < 1e-10)
        assert all(abs(result['B − A (pp)'] + 100 * 76 / 26032) < 1e-10)
        assert len(ns['figures']) == 4
        assert all(len(fig.axes) == 6 for fig in ns['figures'].values())
        assert all(line.get_marker() == 'o' for fig in ns['figures'].values()
                   for ax in fig.axes for line in ax.lines)
        assert len(list(ns['analysis_dir'].glob('*.png'))) == 4
        assert len(list(ns['analysis_dir'].glob('*.pdf'))) == 4
        checks['complete_pair_and_exact_percentage_point_differences'] = True
        checks['historical_context_difference_displayed_without_invalidating_AB'] = ns['historical']['same_environment'] is False
        checks['separate_format_panels_same_round_markers_and_percentage_annotations'] = True
        checks['new_analysis_directory_exports_without_raw_overwrite'] = True
        # Save one explicitly labelled fixture render for manual visual inspection outside the deliverable.
        image = ROOT.parent / 'truncation_notebook_fixture_epoch5.png'
        ns['figures']['epoch5_accuracies'].suptitle('ONTWIKKELFIXTURE — synthetische A/B-waarden, geen onderzoeksresultaat')
        ns['figures']['epoch5_accuracies'].savefig(image, dpi=120, bbox_inches='tight')
        plt.close('all')
        partial = execute(create_fixture(temp / 'partial', complete=False, status='FAIL', pair_status='FAIL'))
        assert not partial['primary_ready'] and partial['endpoint'].empty
        assert set(partial['metrics'].method) == {'direct5', 'A'}
        assert len(partial['frames']['A']) == 30 and partial['frames']['B'].empty
        checks['failed_partial_run_kept_available_points_without_fabricated_endpoint'] = True
        plt.close('all')
        check = execute(create_fixture(temp / 'check', command='check'))
        assert not check['primary_ready'] and check['frames']['A'].empty and check['frames']['B'].empty
        checks['check_without_training_results_opens'] = True
        plt.close('all')
        fail = execute(create_fixture(temp / 'fail_after_epoch5', status='FAIL'))
        assert not fail['primary_ready'] and fail['endpoint'].empty
        checks['parent_failure_blocks_primary_endpoint_despite_complete_metrics'] = True
        plt.close('all')
        pair_fail_folder = create_fixture(temp / 'pair_failure')
        pair = json.loads((pair_fail_folder / 'paired_report.json').read_text())
        pair['checks']['same_train_test_orders'] = False
        (pair_fail_folder / 'paired_report.json').write_text(json.dumps(pair))
        pair_fail = execute(pair_fail_folder)
        assert not pair_fail['primary_ready']
        checks['failed_pairing_check_blocks_primary_endpoint'] = True
        plt.close('all')
        invalid = create_fixture(temp / 'invalid_counts')
        frame = pd.read_csv(invalid / 'arms' / 'A' / 'metrics.csv')
        frame.loc[0, 'top1_percent'] += 1
        frame.to_csv(invalid / 'arms' / 'A' / 'metrics.csv', index=False)
        expect_error(invalid, 'accuracy wijkt af')
        checks['inconsistent_accuracy_rejected'] = True
        invalid_ref = create_fixture(temp / 'invalid_reference')
        with (invalid_ref / 'reference_direct5' / 'metrics.csv').open('a') as file:
            file.write('\n')
        expect_error(invalid_ref, 'Historisch referentiebestand')
        checks['reference_hash_change_rejected'] = True
        assert original == digest_tree(ROOT / 'reference_direct5')
        checks['raw_historical_reference_unchanged'] = True
        for cell in n.build_notebook()['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), 'package_notebook', 'exec')
                assert cell['outputs'] == [] and cell['execution_count'] is None
        checks['package_notebook_compiles_and_contains_no_executed_results'] = True
    report = {'status': 'PASS', 'scope': 'synthetic notebook fixtures; no new SVHN training/accuracy measured',
              'checks': checks}
    (ROOT / 'local_validation' / 'notebook_validation_report.json').write_text(
        json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
