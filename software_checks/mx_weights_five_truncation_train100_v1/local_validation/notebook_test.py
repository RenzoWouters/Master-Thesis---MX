"""Notebook fixture tests only; no new SVHN training or research accuracy."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('notebook_support_under_test', ROOT / 'notebook_support.py')
n = importlib.util.module_from_spec(spec)
spec.loader.exec_module(n)
PAIR_KEYS = ('arm_labels_correct', 'both_arms_completed', 'same_initialization_state', 'same_initial_rng',
             'same_protocol_except_E3M2_route', 'same_environment', 'same_execution_settings',
             'same_dataset', 'same_transforms', 'same_source', 'expected_routes',
             'same_train_test_orders', 'same_epoch_rng_states', 'same_package', 'expected_training_protocol',
             'full_epoch_evidence_verified', 'metric_history_agreement', 'expected_training_counts_lr_schedule')


def digest_tree(folder):
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob('*') if p.is_file()}


def json_write(path, data):
    path.write_text(json.dumps(data), encoding='utf-8')


def create_fixture(folder, command='compare', arm='A', epochs=100, status='PASS', pair_status='PASS'):
    folder.mkdir()
    root_report = {'package': n.PACKAGE, 'command': command, 'status': status, 'synthetic_fixture_only': True}
    if command == 'train':
        root_report.update(arm=arm, completed_epochs=epochs, full_training_completed=epochs == 100)
    json_write(folder / 'report.json', root_report)
    if command == 'compare':
        json_write(folder / 'paired_report.json', {'status': pair_status,
            'checks': {key: True for key in PAIR_KEYS},
            'historical_reference_compatibility': {'same_environment': False, 'same_initialization_state': True}})
    arms = ('A', 'B') if command == 'compare' else (arm,) if command == 'train' else ()
    for current in arms:
        out = folder / 'arms' / current if command == 'compare' else folder
        out.mkdir(parents=True, exist_ok=True)
        frame = pd.read_csv(ROOT / 'reference_direct100' / 'metrics.csv')
        frame = frame[frame.epoch <= epochs].copy()
        frame['correct1'] -= 37 if current == 'A' else 113
        frame['top1_percent'] = 100.0 * frame.correct1 / frame.n
        frame.to_csv(out / 'metrics.csv', index=False)
        if command == 'compare':
            json_write(out / 'report.json', {'package': n.PACKAGE, 'command': 'train', 'arm': current,
                'status': 'PASS' if epochs == 100 else status, 'completed_epochs': epochs,
                'synthetic_fixture_only': True})
        history = json.loads((ROOT / 'reference_direct100' / 'training_history.json').read_text())
        history['epochs'] = history['epochs'][:epochs]
        json_write(out / 'training_history.json', history)
    n.write_notebook(folder)
    return folder


def execute(folder, export=False):
    notebook = json.loads((folder / n.NOTEBOOK_NAME).read_text())
    namespace = {'__name__': '__notebook_fixture__'}
    plt.show = lambda: None
    with contextlib.redirect_stdout(io.StringIO()):
        for index, cell in enumerate(notebook['cells']):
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
        assert fragment in str(error), str(error)
    else:
        raise AssertionError('Missing expected error: ' + fragment)


def main():
    checks = {}
    original = digest_tree(ROOT / 'reference_direct100')
    with tempfile.TemporaryDirectory(prefix='truncation_train100_notebook_') as directory:
        temporary = Path(directory)
        full = execute(create_fixture(temporary / 'compare'), export=True)
        assert full['pair_ready'] and full['primary_ready'] and not full['single_ready']
        assert len(full['endpoint']) == 15 and len(full['comparison']) == 5
        assert all(abs(full['comparison']['A − direct (pp)'] + 100 * 37 / 26032) < 1e-10)
        assert all(abs(full['comparison']['B − A (pp)'] + 100 * 76 / 26032) < 1e-10)
        assert len(full['metrics']) == 3000
        assert len(full['figures']) == 4
        assert all(len(fig.axes) == 6 for fig in full['figures'].values())
        assert len(list(full['analysis_dir'].glob('*.png'))) == 4
        assert len(list(full['analysis_dir'].glob('*.pdf'))) == 4
        assert full['historical']['same_environment'] is False
        checks['complete_pair_fixed_epoch100_and_exact_pp_differences'] = True
        checks['historical_context_difference_displayed_without_invalidating_pair'] = True
        checks['separate_panels_categorical_dots_percentages_and_100_epoch_curves'] = True
        checks['new_analysis_folder_without_overwriting_raw_reference'] = True
        fixture_image = ROOT.parent / 'truncation_train100_notebook_fixture.png'
        full['figures']['epoch100_accuracies'].suptitle('ONTWIKKELFIXTURE — synthetische A/B-waarden, geen onderzoeksresultaat')
        full['figures']['epoch100_accuracies'].savefig(fixture_image, dpi=120, bbox_inches='tight')
        full['figures']['test_accuracy_curves'].suptitle('ONTWIKKELFIXTURE — synthetische A/B-curves, geen onderzoeksresultaat')
        full['figures']['test_accuracy_curves'].savefig(ROOT.parent / 'truncation_train100_notebook_curves_fixture.png', dpi=120, bbox_inches='tight')
        plt.close('all')

        for arm in ('A', 'B'):
            single = execute(create_fixture(temporary / ('single_' + arm), command='train', arm=arm))
            assert single['single_ready'] and single['primary_ready'] and not single['pair_ready']
            assert single['endpoint_methods'] == ['direct100', arm]
            assert len(single['endpoint']) == 10
            assert 'B − A (pp)' not in single['comparison']
            other = 'B' if arm == 'A' else 'A'
            assert single['frames'][other].empty and other not in single['arm_reports']
            plt.close('all')
        checks['standalone_A_and_B_without_other_arm_or_fabricated_pair'] = True

        partial = execute(create_fixture(temporary / 'paused', command='train', epochs=49,
                                         status='STOPPED_AT_EPOCH_BOUNDARY'))
        assert not partial['primary_ready'] and partial['endpoint'].empty
        assert partial['plot_end_epoch'] == 49 and len(partial['frames']['A']) == 490
        checks['paused_run_keeps_curves_and_blocks_epoch100'] = True
        plt.close('all')
        check = execute(create_fixture(temporary / 'check', command='check'))
        assert not check['primary_ready'] and check['frames']['A'].empty and check['frames']['B'].empty
        failed_check = execute(create_fixture(temporary / 'failed_check', command='check', status='FAIL'))
        assert not failed_check['primary_ready']
        checks['check_and_failed_dependency_report_without_training_open'] = True
        plt.close('all')
        failed = execute(create_fixture(temporary / 'failed_export', command='train', status='FAIL'))
        assert not failed['primary_ready'] and failed['endpoint'].empty
        checks['failure_after_epoch100_blocks_primary_endpoint'] = True
        plt.close('all')

        empty_dir = create_fixture(temporary / 'empty_metrics', command='train', status='FAIL')
        (empty_dir / 'metrics.csv').write_text('')
        empty = execute(empty_dir)
        assert not empty['primary_ready'] and empty['frames']['A'].empty
        checks['empty_interrupted_metric_file_remains_empty'] = True
        plt.close('all')

        bad_pair_dir = create_fixture(temporary / 'bad_pair')
        pair = json.loads((bad_pair_dir / 'paired_report.json').read_text())
        pair['checks']['same_package'] = False
        json_write(bad_pair_dir / 'paired_report.json', pair)
        bad_pair = execute(bad_pair_dir)
        assert not bad_pair['primary_ready'] and not bad_pair['checks_ok']
        checks['additional_pair_evidence_failure_blocks_primary_endpoint'] = True
        plt.close('all')

        bad_counts = create_fixture(temporary / 'bad_counts', command='train')
        frame = pd.read_csv(bad_counts / 'metrics.csv')
        frame.loc[0, 'top1_percent'] += 1
        frame.to_csv(bad_counts / 'metrics.csv', index=False)
        expect_error(bad_counts, 'accuracy wijkt af')
        checks['incorrect_accuracy_counts_rejected'] = True
        bad_lr = create_fixture(temporary / 'bad_lr', command='train')
        frame = pd.read_csv(bad_lr / 'metrics.csv')
        frame.loc[frame.epoch == 51, 'lr'] = .001
        frame.to_csv(bad_lr / 'metrics.csv', index=False)
        expect_error(bad_lr, 'learningrateplanning')
        checks['off_by_one_learningrate_boundary_rejected'] = True
        bad_ref = create_fixture(temporary / 'bad_ref', command='train')
        with (bad_ref / 'reference_direct100' / 'metrics.csv').open('a') as handle:
            handle.write('\n')
        expect_error(bad_ref, 'Historisch referentiebestand')
        checks['changed_historical_reference_hash_rejected'] = True
        for cell in n.build_notebook()['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), 'package_notebook', 'exec')
                assert cell['outputs'] == [] and cell['execution_count'] is None
        assert original == digest_tree(ROOT / 'reference_direct100')
        checks['unexecuted_portable_notebook_and_immutable_reference'] = True
    report = {'status': 'PASS', 'scope': 'synthetic notebook fixtures; no new SVHN data or training', 'checks': checks}
    (ROOT / 'local_validation' / 'notebook_validation_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
