"""Public CLI integration checks, using synthetic CPU input only.

No SVHN training is launched. Logs and the default report go to a fresh
temporary directory. Existing experiment results are never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def verify_feedback(run):
    with ZipFile(run / 'feedback_bundle.zip') as archive:
        assert archive.testzip() is None
        manifest = json.loads(archive.read('feedback_manifest.json'))
        assert set(archive.namelist()) == set(manifest) | {'feedback_manifest.json'}
        for name, info in manifest.items():
            value = archive.read(name)
            assert len(value) == info['bytes']
            assert hashlib.sha256(value).hexdigest() == info['sha256'], name
        assert 'reference_direct100/REFERENCE_MANIFEST.json' in manifest
        assert 'MX_five_truncation_train100_resultaten.ipynb' in manifest
        return len(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-out', type=Path)
    args = parser.parse_args()
    if args.report_out is not None and args.report_out.exists():
        raise FileExistsError(args.report_out)
    output = Path(tempfile.mkdtemp(prefix='mx_truncation100_cli_'))
    report = {'status': 'RUNNING', 'scope': 'synthetic CPU CLI and failure-path checks; no SVHN training',
              'temporary_output_root': str(output), 'cases': {}}
    cases = [
        ('synthetic_check', [], ['check', '--device', 'cpu', '--local-validation'], 0),
        ('missing_dependencies', ['-S'], ['check', '--device', 'cpu', '--local-validation'], 1),
        ('require_explicit_arm', [], ['train'], 2),
        ('reject_automatic_both', [], ['train', '--arm', 'both'], 2),
        ('reject_CPU_training', [], ['train', '--arm', 'A', '--device', 'cpu', '--local-validation'], 2),
        ('compare_without_training_data', ['-S'], ['compare'], 1),
    ]
    for label, options, arguments, expected in cases:
        target = output / label
        command = [sys.executable, '-B'] + options + [str(ROOT / 'run_train.py')] + arguments
        command += ['--output-root', str(target)]
        result = subprocess.run(command, text=True, encoding='utf-8', errors='replace',
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (output / (label + '.log')).write_text(result.stdout, encoding='utf-8')
        assert result.returncode == expected, (label, result.returncode, result.stdout[-3000:])
        footer = 'GLOBAAL RESULTAAT: ' + ('PASS' if expected == 0 else 'FAIL')
        assert result.stdout.splitlines()[-1] == footer, label
        case = {'exit_code': result.returncode, 'last_line': footer}
        if expected != 2:
            directories = [p for p in target.iterdir() if p.is_dir()]
            assert len(directories) == 1
            run = directories[0]
            data = json.loads((run / 'report.json').read_text())
            assert data['status'] == ('PASS' if expected == 0 else 'FAIL')
            assert 'arm' not in data
            case['verified_feedback_members'] = verify_feedback(run)
            if label == 'synthetic_check':
                assert data['checked_arms'] == ['A', 'B']
                assert data['synthetic_checks_only'] and not data['svhn_accuracy_measured']
                assert data['numerical_checks']['status'] == 'PASS'
                assert data['synthetic_training_checks']['status'] == 'PASS'
                case['numeric_code_scale_pairs'] = data['numerical_checks']['exhaustive_single_step_code_scale_pairs']
            elif label == 'missing_dependencies':
                assert 'ModuleNotFoundError' in data['error'], data['error']
            else:
                assert data['command'] == 'compare'
                assert 'ModuleNotFoundError' not in data['error'], data['error']
                case['comparison_requires_no_third_party_runtime'] = True
        else:
            assert not target.exists(), 'Rejected command must not create a run.'
        report['cases'][label] = case
        print(label + ': PASS', flush=True)
    report['status'] = 'PASS'
    destination = args.report_out or output / 'cli_integration_report.json'
    with destination.open('x', encoding='utf-8') as file:
        json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write('\n')
    print(destination, flush=True)


if __name__ == '__main__':
    main()
