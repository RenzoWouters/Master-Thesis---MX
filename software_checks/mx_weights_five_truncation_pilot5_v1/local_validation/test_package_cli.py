"""Integrated CLI/report/archive checks; synthetic CPU only, no SVHN data.

Run with an interpreter that has the project's dependencies available.
Every test creates a new output directory; no experiment result is overwritten.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]


def checked_bundle(run):
    with ZipFile(run / 'feedback_bundle.zip') as archive:
        assert archive.testzip() is None
        manifest = json.loads(archive.read('feedback_manifest.json'))
        assert set(archive.namelist()) == set(manifest) | {'feedback_manifest.json'}
        for name, info in manifest.items():
            content = archive.read(name)
            assert len(content) == info['bytes']
            assert hashlib.sha256(content).hexdigest() == info['sha256'], name
        for name in ('report.json', 'MX_five_truncation_pilot5_resultaten.ipynb',
                     'reference_direct5/REFERENCE_MANIFEST.json', 'reference_direct5/metrics.csv'):
            assert name in manifest, name
        assert not any(name.endswith('feedback_bundle.zip') for name in manifest)
        return len(manifest)


def main():
    output = Path(tempfile.mkdtemp(prefix='mx_truncation_pilot_cli_'))
    results = {'status': 'RUNNING', 'scope': 'CPU CLI integration; no SVHN data or accuracy',
               'temporary_output_root': str(output), 'cases': {}}
    cases = [
        ('synthetic_check', [sys.executable, '-B'], ['check', '--device', 'cpu', '--local-validation'], 0),
        ('missing_dependencies', [sys.executable, '-B', '-S'], ['check', '--device', 'cpu', '--local-validation'], 1),
        ('reject_CPU_training', [sys.executable, '-B'], ['train', '--device', 'cpu', '--local-validation'], 2),
    ]
    for label, interpreter, arguments, expected_code in cases:
        target = output / label
        command = interpreter + [str(ROOT / 'run_train.py')] + arguments + ['--output-root', str(target)]
        process = subprocess.run(command, text=True, encoding='utf-8', errors='replace',
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (output / (label + '.log')).write_text(process.stdout, encoding='utf-8')
        expected_footer = 'GLOBAAL RESULTAAT: ' + ('PASS' if expected_code == 0 else 'FAIL')
        assert process.returncode == expected_code, (label, process.returncode, process.stdout[-2500:])
        assert process.stdout.splitlines()[-1] == expected_footer, label
        case = {'exit_code': process.returncode, 'last_line': expected_footer}
        if label != 'reject_CPU_training':
            runs = list(target.glob('*_check'))
            assert len(runs) == 1
            run = runs[0]
            report = json.loads((run / 'report.json').read_text())
            assert 'arm' not in report, 'A failed check must remain a paired parent report.'
            assert report['status'] == ('PASS' if expected_code == 0 else 'FAIL')
            case['bundle_members_verified'] = checked_bundle(run)
            case['report_recognized_as_parent'] = True
            if label == 'synthetic_check':
                assert report['checked_arms'] == ['A', 'B']
                assert report['synthetic_checks_only'] and not report['svhn_accuracy_measured']
                assert report['numerical_checks']['status'] == 'PASS'
                assert report['synthetic_training_checks']['status'] == 'PASS'
                case['numeric_code_scale_pairs'] = report['numerical_checks']['exhaustive_single_step_code_scale_pairs']
                case['both_QAT_arms_checked'] = True
            else:
                assert 'ModuleNotFoundError' in report['error'], report['error']
                case['missing_dependency_reported'] = True
        else:
            assert not target.exists(), 'Rejected training must not create a training run.'
        results['cases'][label] = case
        print(label + ': PASS', flush=True)
    results['status'] = 'PASS'
    report_path = ROOT / 'local_validation' / 'cli_integration_report.json'
    with report_path.open('x', encoding='utf-8') as file:
        json.dump(results, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write('\n')
    print(report_path, flush=True)


if __name__ == '__main__':
    main()
