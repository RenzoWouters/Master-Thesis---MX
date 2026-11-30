"""Developer fixtures for notebook guards; no new SVHN result is generated.

All NEW probe scores below are synthetic. Real source scores are used only
to test the reference-control logic. Files stay outside the experiment package.
"""
from pathlib import Path
import ast
import contextlib
import copy
import csv
import io
import json
import os
import shutil
import sys
import tempfile

os.environ['MPLBACKEND'] = 'Agg'
PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
import notebook_support as ns
import matplotlib.pyplot as plt

FIELDS = ['variant', 'group', 'source_format', 'target_format', 'route',
          'scale_exponent_delta', 'n', 'correct1', 'correct5', 'top1_percent',
          'top5_percent', 'hard_ce', 'delta_direct_pp', 'seconds']
with (PACKAGE / 'source_inputs/metrics_epoch_00100.csv').open() as file:
    REFERENCE = {row['weight_format']: row for row in csv.DictReader(file)
                 if row['phase'] == 'test' and row['epoch'] == '100'}


def fixture(root, name, with_metrics=True, n=26032, mutate_rows=None, mutate_report=None):
    out = root / name
    out.mkdir()
    report = {'status': 'PASS', 'command': 'evaluate', 'synthetic_fixture_only': True,
              'evaluation_complete': n == 26032, 'svhn_accuracy_measured': True,
              'completed_examples': n, 'direct_reference_check': {'status': 'PASS'},
              'chain_equality_check': {'status': 'PASS'}, 'frozen_model_check': {'status': 'PASS'}}
    if mutate_report:
        mutate_report(report)
    (out / 'report.json').write_text(json.dumps(report), encoding='utf-8')
    rows = []
    for i, variant in enumerate(ns.EXPECTED):
        ref = REFERENCE[variant['target_format']]
        base = round(n * int(ref['correct1']) / 26032)
        if variant['group'] == 'direct':
            correct = base
            correct5 = round(n * int(ref['correct5']) / 26032)
        else:
            # Deliberately diverse fixtures exercise labels near 0 and high accuracy.
            correct = max(0, base - round(n * (0.12 + (i % 3) * 0.06)))
            correct5 = max(correct, round(n * 0.93))
        if variant['variant'].startswith('chain_E4M3_'):
            correct = max(0, base - round(n * 0.18))
            correct5 = max(correct, round(n * 0.93))
        if variant['variant'] == 'chain_E5M2_E3M2_E2M1':
            correct = 0
        rows.append({**{key: variant[key] for key in
                        ['variant', 'group', 'source_format', 'target_format', 'scale_exponent_delta']},
                     'route': ' -> '.join(variant['route']), 'n': n, 'correct1': correct,
                     'correct5': correct5, 'top1_percent': 100 * correct / n,
                     'top5_percent': 100 * correct5 / n, 'hard_ce': 0.4,
                     'delta_direct_pp': 100 * (correct - base) / n, 'seconds': 1.25})
    if mutate_rows:
        rows = mutate_rows(rows)
    if with_metrics:
        with (out / 'metrics.csv').open('x', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    ns.write_notebook(out)
    for name in ['SOURCE_INPUTS.json', 'report.json', 'metrics_epoch_00100.csv',
                 'dataset_manifest.json', 'test_predictions_epoch_00100.npz', 'test_order_epoch_00100.npy']:
        origin = PACKAGE / name if name == 'SOURCE_INPUTS.json' else PACKAGE / 'source_inputs' / name
        assert (out / 'reference_data' / name).read_bytes() == origin.read_bytes()
    return out


def execute(out):
    notebook = json.loads((out / ns.NOTEBOOK_NAME).read_text())
    assert all(cell.get('execution_count') is None and not cell.get('outputs')
               for cell in notebook['cells'] if cell['cell_type'] == 'code')
    namespace = {}
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                text = ''.join(cell['source'])
                ast.parse(text)
                exec(compile(text, str(out / ns.NOTEBOOK_NAME), 'exec'), namespace)
    (out / 'notebook_stdout.txt').write_text(capture.getvalue(), encoding='utf-8')
    return namespace


def main():
    root = Path(tempfile.mkdtemp(prefix='mx_five_truncation_notebook_'))
    report = {'status': 'RUNNING', 'scope': 'Synthetic NEW-probe fixtures; real source identity and source controls; no new SVHN accuracy.',
              'checks': [], 'fixture_directory': str(root)}
    out = fixture(root, 'complete13')
    scope = execute(out)
    assert scope['evaluation_valid'] and len(scope['results_table']) == 13
    assert len(scope['fig_accuracy'].axes) == 3
    assert [len(ax.get_yticklabels()) for ax in scope['fig_accuracy'].axes] == [2, 3, 6]
    labels = [t.get_text() for t in scope['fig_accuracy'].axes[-1].get_yticklabels()]
    assert 'E4M3 → E2M3 → E2M1' in labels and 'E4M3 → E3M2 → E2M1' in labels
    scope['fig_accuracy'].suptitle('SYNTHETISCHE LAYOUTTEST — GEEN NIEUWE ONDERZOEKSRESULTATEN', fontsize=12)
    scope['fig_accuracy'].savefig(root / 'synthetic_accuracy_layout.png', dpi=110)
    report['checks'].append({'case': 'all13_including_three_chains_and_zero_accuracy', 'status': 'PASS'})
    plt.close('all')

    cases = [
        ('check_only', {'with_metrics': False, 'mutate_report': lambda r: r.update(command='check', completed_examples=0,
                     svhn_accuracy_measured=False, evaluation_complete=False)}),
        ('partial_examples', {'n': 128}),
        ('missing_third_chain', {'mutate_rows': lambda rows: [row for row in rows
                     if row['variant'] != 'chain_E4M3_E3M2_E2M1']}),
        ('failed_direct_control', {'mutate_report': lambda r: r.update(status='FAIL', evaluation_complete=False,
                     direct_reference_check={'status': 'FAIL'})}),
        ('missing_frozen_check', {'mutate_report': lambda r: r.pop('frozen_model_check')}),
    ]
    for name, kwargs in cases:
        out = fixture(root, name, **kwargs)
        scope = execute(out)
        assert not scope['evaluation_valid'] and scope['fig_accuracy'] is None
        report['checks'].append({'case': name, 'status': 'PASS'})

    def wrong_delta(rows):
        rows[5]['delta_direct_pp'] += 0.1
        return rows
    def wrong_accuracy(rows):
        rows[5]['top1_percent'] += 0.1
        return rows
    def wrong_route(rows):
        rows[5]['route'] = 'E5M2 -> E2M3'
        return rows
    def wrong_chain(rows):
        row = next(row for row in rows if row['variant'] == 'chain_E4M3_E3M2_E2M1')
        row['correct1'] += 1
        row['top1_percent'] = 100 * row['correct1'] / row['n']
        baseline = next(row for row in rows if row['variant'] == 'direct_E2M1')['top1_percent']
        row['delta_direct_pp'] = row['top1_percent'] - baseline
        return rows
    rejection_cases = [('duplicate_rows', lambda rows: rows + [copy.deepcopy(rows[0])]),
                       ('incorrect_accuracy', wrong_accuracy), ('incorrect_delta', wrong_delta),
                       ('incorrect_route', wrong_route), ('different_E4_chain_counts', wrong_chain),
                       ('nonfinite_value', lambda rows: [{**row, 'hard_ce': float('nan')} if i == 0 else row
                                                       for i, row in enumerate(rows)])]
    for name, mutation in rejection_cases:
        out = fixture(root, name, mutate_rows=mutation)
        try:
            execute(out)
        except ValueError as exc:
            report['checks'].append({'case': name, 'status': 'PASS_expected_rejection', 'error': str(exc)})
        else:
            raise AssertionError('Expected rejection: ' + name)
    out = fixture(root, 'tampered_reference')
    with (out / 'reference_data/metrics_epoch_00100.csv').open('a') as file:
        file.write('\n')
    try:
        execute(out)
    except ValueError as exc:
        report['checks'].append({'case': 'tampered_reference', 'status': 'PASS_expected_rejection', 'error': str(exc)})
    else:
        raise AssertionError('Tampered reference accepted')

    out = fixture(root, 'missing_reference')
    (out / 'reference_data/SOURCE_INPUTS.json').unlink()
    scope = execute(out)
    assert not scope['evaluation_valid'] and scope['fig_accuracy'] is None
    report['checks'].append({'case': 'missing_reference', 'status': 'PASS'})
    report['status'] = 'PASS'
    report['checks_total'] = len(report['checks'])
    target = PACKAGE / 'local_validation/notebook_validation_report.json'
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == '__main__':
    main()
