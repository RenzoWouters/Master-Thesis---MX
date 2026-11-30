"""Two independent fresh five-epoch training arms, one paired feedback bundle.

The parent uses only the standard library. Missing torch/CUDA/dependencies in
a child are reported and retained before the final global FAIL is printed.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import warnings

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PACKAGE = 'mx_weights_five_truncation_pilot5_v1'

# train_arm imports no heavy dependencies at module import time.
import train_arm as worker


def parse_args(argv=None):
    project = ROOT.parent.parent if ROOT.parent.name == 'software_checks' else Path.cwd()
    parser = argparse.ArgumentParser(description='Gepaarde vijf-epochproef: A en B, ieder vanaf nul; alleen de E3M2-route verschilt.')
    parser.add_argument('command', choices=['check', 'train'])
    parser.add_argument('--data-root', type=Path, default=project / 'data' / 'svhn')
    parser.add_argument('--output-root', type=Path, default=project / 'mx_runs' / PACKAGE)
    parser.add_argument('--device', choices=['cuda', 'cuda:0', 'cpu'], default='cuda:0')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--local-validation', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.local_validation and (args.command != 'check' or args.device != 'cpu'):
        parser.error('--local-validation is alleen een interne CPU-check, geen datatraining.')
    if args.device == 'cpu' and not args.local_validation:
        parser.error('De gebruikersproef vereist CUDA; geen automatische CPU-fallback.')
    if args.command == 'check' and args.download:
        parser.error('check gebruikt en downloadt geen dataset.')
    args.arm = 'A'  # Runtime context only; check tests both arms.
    return args


def launch_arm(args, out, arm, log):
    command = [sys.executable, '-u', str(ROOT / 'train_arm.py'), '--arm', arm,
               '--output-dir', str(out / 'arms' / arm), '--data-root', str(args.data_root.resolve()),
               '--device', args.device]
    if args.download:
        command.append('--download')
    log('START ARM ' + arm + ': nieuwe interpreter, nieuwe initialisatie, epochs 1 tot en met 5.')
    child_environment = os.environ.copy()
    child_environment['PYTHONIOENCODING'] = 'utf-8'
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding='utf-8', errors='replace', bufsize=1,
                               env=child_environment)
    try:
        for line in process.stdout:
            log('[ARM ' + arm + '] ' + line.rstrip('\r\n'))
        code = process.wait()
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        raise
    finally:
        process.stdout.close()
    path = out / 'arms' / arm / 'report.json'
    if path.is_file():
        report = json.loads(path.read_text(encoding='utf-8'))
    else:
        report = {'status': 'MISSING_CHILD_REPORT', 'completed_epochs': 0}
    return {'exit_code': code, 'report': report,
            'report_relative': str(path.relative_to(out)).replace('\\', '/')}


def run_pair(args, out, report, log):
    import pair_support
    manifest, reuse = worker.verify_package()
    report.update(package_sha256=manifest, source_reuse=reuse)
    reports = {}
    pair = {'schema': 'mx-five-truncation-pilot5-pair-v1', 'status': 'FAIL', 'arms': {},
            'checks': {}, 'epoch_pairs': [], 'comparison': []}
    try:
        for arm in ('A', 'B'):
            result = launch_arm(args, out, arm, log)
            reports[arm] = result
            report['arms'] = {name: {'exit_code': value['exit_code'],
                                    'status': value['report']['status'],
                                    'completed_epochs': value['report'].get('completed_epochs', 0),
                                    'report': value['report_relative']}
                              for name, value in reports.items()}
            pair['arms'] = report['arms']
            worker.require(result['exit_code'] == 0 and result['report']['status'] == 'PASS'
                           and result['report']['completed_epochs'] == 5,
                           'Arm ' + arm + ' is niet volledig geslaagd; zie het armrapport en de behouden ruwe uitvoer.')
        pair = pair_support.audit_pair(out, ROOT / 'reference_direct5')
        worker.require(pair['status'] == 'PASS', 'A/B-koppelcontrole mislukt: ' +
                       ', '.join(k for k, v in pair['checks'].items() if not v))
        log('KOPPELCONTROLE PASS: dezelfde initialisatie, RNG-stromen, datasetvolgorden en overige instellingen.')
        for row in pair['comparison']:
            log(f"Epoch 5 {row['weight_format']}: A {row['A_top1_percent']:.6f}% | "
                f"B {row['B_top1_percent']:.6f}% | direct5 {row['direct5_top1_percent']:.6f}%")
        report.update(completed_epochs_per_arm=5, synthetic_checks_only=False,
                      svhn_accuracy_measured=True, pairing_checks=pair['checks'])
        worker.verify_package()
    except BaseException as exc:
        pair['status'] = 'FAIL'
        pair['error'] = repr(exc)
        raise
    finally:
        worker.write_json(out / 'paired_report.json', pair)


def main(argv=None):
    args = parse_args(argv)
    if args.command == 'check' and args.device.startswith('cuda'):
        # Process-local check setting. Training is always a separate invocation
        # and preserves the original non-deterministic benchmark backend policy.
        if os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in (':4096:8', ':16:8'):
            os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    out = (args.output_root / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + args.command)).resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = {'schema': 'mx-five-truncation-pilot5-report-v1', 'status': 'RUNNING',
              'package': PACKAGE, 'command': args.command,
              'started_at': datetime.now().astimezone().isoformat(), 'output_directory': str(out),
              'interpreter': sys.executable, 'arms': {}, 'warnings': [],
              'limitations': ['Two fresh five-epoch arms, one fixed seed; an exploratory pilot.',
                              'Historical direct5 reference is not a third new training arm.',
                              'Same RNG streams do not guarantee bit-identical CUDA results.',
                              'FP32 numerical MX emulator with A32; no measured native MX performance.']}
    log = worker.Log(out / 'run.log')
    started, exit_code = time.perf_counter(), 1
    grouped_warnings = {}
    def warning_handler(message, category, filename, lineno, file=None, line=None):
        key = (category.__name__, str(message), str(filename), int(lineno))
        if key not in grouped_warnings:
            grouped_warnings[key] = {'category': key[0], 'message': key[1],
                                     'file': key[2], 'line': key[3], 'count': 0}
            log('WAARSCHUWING (herhalingen worden geteld): ' + key[1])
        grouped_warnings[key]['count'] += 1
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('always')
            warnings.showwarning = warning_handler
            log('RESULTATENMAP: ' + str(out))
            if args.command == 'check':
                ctx = worker.create_context(args, out, report, log)
                worker.run_check(ctx, out, log)
                report.pop('arm', None)
                report['checked_arms'] = ['A', 'B']
            else:
                log('GEPAARDE PROEF: arm A gevolgd door arm B; elk volledig vanaf nul, elk vijf epochs.')
                run_pair(args, out, report, log)
            report['status'], exit_code = 'PASS', 0
    except BaseException as exc:
        report['status'] = 'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAIL'
        report['error'], report['traceback'] = repr(exc), traceback.format_exc()
        exit_code = 130 if isinstance(exc, KeyboardInterrupt) else 1
        log(report['status'] + ': ' + str(exc))
        log(report['traceback'])
    finally:
        # create_context uses arm A to initialize a runtime for checks. The
        # containing report remains a paired/check report even if imports fail.
        report.pop('arm', None)
        report['warnings'] = list(grouped_warnings.values())
        report['ended_at'] = datetime.now().astimezone().isoformat()
        report['session_wall_seconds'] = time.perf_counter() - started
        try:
            from notebook_support import write_notebook
            write_notebook(out)
            for source, destination in [('README.md', 'README_experiment.md'),
                                        ('PROTOCOL.md', 'PROTOCOL_experiment.md')]:
                shutil.copy2(ROOT / source, out / destination)
        except BaseException as exc:
            report['reporting_error'] = repr(exc)
            report['status'], exit_code = 'FAIL', 1
            log('RAPPORTAGE FAIL: ' + str(exc))
        log('EINDSTATUS GEPAARDE PROEF: ' + report['status'])
        log.handle.close()
        worker.write_json(out / 'warnings_summary.json', report['warnings'])
        worker.write_json(out / 'report.json', report)
        bundle = worker.feedback_bundle(out)
        print('Resultaten: ' + str(out), flush=True)
        print('Stuur dit bestand terug: ' + str(bundle), flush=True)
    return exit_code


if __name__ == '__main__':
    code = 1
    try:
        code = main()
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    except BaseException:
        traceback.print_exc()
        code = 1
    finally:
        print('GLOBAAL RESULTAAT: ' + ('PASS' if code == 0 else 'FAIL'), flush=True)
    raise SystemExit(code)
