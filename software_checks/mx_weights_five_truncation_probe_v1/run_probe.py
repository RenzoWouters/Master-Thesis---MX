"""Numerical checks and thirteen frozen post-hoc MX inference variants.

The source checkpoint, datasets and earlier results are read-only. Heavy imports
are delayed until after the run directory exists, so dependency errors also
produce a report and the final global terminal verdict.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
import warnings
from zipfile import ZIP_DEFLATED, ZipFile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PACKAGE = 'mx_weights_five_truncation_probe_v1'
EXPECTED_TEST_EXAMPLES = 26032
DIRECT_FORMATS = ('E4M3', 'E5M2', 'E2M3', 'E3M2', 'E2M1')
EQUAL_CHAINS = ('chain_E4M3_E2M3_E2M1', 'chain_E4M3_E3M2_E2M1')
LOGIT_ATOL = 1e-6
LOGIT_RTOL = 1e-5


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as file:
        json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write('\n')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class Log:
    def __init__(self, path):
        self.handle = Path(path).open('x', encoding='utf-8', newline='\n')

    def __call__(self, message):
        text = str(message)
        print(text, flush=True)
        self.handle.write(text + '\n')
        self.handle.flush()


def verify_package():
    manifest = json.loads((ROOT / 'PACKAGE_SHA256.json').read_text(encoding='utf-8'))
    for name, expected in manifest.items():
        require(sha256(ROOT / name) == expected, 'Pakketbestand gewijzigd: ' + name)
    reuse = json.loads((ROOT / 'REUSE_MANIFEST.json').read_text(encoding='utf-8'))
    for name, expected in reuse['byte_identical_files'].items():
        require(sha256(ROOT / name) == expected, 'Hergebruikte bron gewijzigd: ' + name)
    source = json.loads((ROOT / 'SOURCE_INPUTS.json').read_text(encoding='utf-8'))
    for name, entry in source['files'].items():
        path = ROOT / 'source_inputs' / name
        require(path.stat().st_size == entry['bytes'] and sha256(path) == entry['sha256'],
                'Ingesloten onderzoeksbron gewijzigd: ' + name)
    return manifest, reuse, source


def dependencies(out, log, local_validation):
    if local_validation:
        log('LOKALE CPU-VALIDATIE: synthetische invoer; geen SVHN-accuracy.')
        return {'scope': 'Internal CPU validation; user-version and pip-check gates not exercised.'}
    for verb in ('freeze', 'check'):
        result = subprocess.run([sys.executable, '-m', 'pip', verb], capture_output=True,
                                text=True, encoding='utf-8', errors='replace')
        with (out / ('pip_' + verb + '.txt')).open('x', encoding='utf-8') as file:
            file.write(result.stdout + result.stderr)
        require(result.returncode == 0,
                f'pip {verb} mislukt; zie pip_{verb}.txt. Er wordt niets geïnstalleerd.')
    log('Afhankelijkheden: pip check geslaagd.')
    return {'pip_freeze': 'PASS', 'pip_check': 'PASS'}


def model_state_hash(model):
    """Hash every parameter and buffer; read-only and independent of device."""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        cpu = value.detach().contiguous().cpu()
        digest.update(name.encode('utf-8'))
        digest.update(str(cpu.dtype).encode('ascii'))
        digest.update(str(tuple(cpu.shape)).encode('ascii'))
        digest.update(cpu.numpy().tobytes())
    return digest.hexdigest()


def frozen_state(models):
    result = {}
    for name, model in models.items():
        require(not any(module.training for module in model.modules()),
                'Model of submodule staat niet in evaluatiemodus: ' + name)
        require(not any(parameter.requires_grad for parameter in model.parameters()),
                'Model bevat trainbare parameters: ' + name)
        require(all(parameter.grad is None for parameter in model.parameters()),
                'Model bevat opgeslagen gradiënten: ' + name)
        result[name] = model_state_hash(model)
    return result


def _sync(torch, device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def _metric_rows(variants, totals, completed, direct_scores):
    rows = []
    for item in variants:
        value = totals[item['variant']]
        accuracy = 100.0 * value['correct1'] / completed if completed else None
        rows.append({
            'variant': item['variant'], 'group': item['group'],
            'source_format': item['source_format'], 'target_format': item['target_format'],
            'route': ' -> '.join(item['route']),
            'scale_exponent_delta': item['scale_exponent_delta'],
            'n': completed, 'correct1': value['correct1'], 'correct5': value['correct5'],
            'top1_percent': accuracy,
            'top5_percent': 100.0 * value['correct5'] / completed if completed else None,
            'hard_ce': value['loss_sum'] / completed if completed else None,
            'delta_direct_pp': (accuracy - direct_scores[item['target_format']]
                                if accuracy is not None else None),
            'seconds': value['seconds'],
        })
    return rows


def _write_csv(path, rows):
    import csv
    require(bool(rows), 'Geen rijen voor ' + str(path))
    with Path(path).open('x', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_evaluation(ctx, loader, device, out, report, log, *,
                   expected_n=EXPECTED_TEST_EXAMPLES, synthetic_only=False,
                   strict_reference=True):
    """Evaluate each route independently and commit only complete minibatches.

    The configurable size exists solely for developer fixtures. The public CLI
    always requires all 26,032 official test examples and the original labels.
    No optimizer, backward call or BatchNorm recalibration is used.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    out = Path(out)
    variants = ctx.variants
    names = [item['variant'] for item in variants]
    require(len(names) == 13 and len(set(names)) == 13, 'Verwacht precies dertien unieke varianten.')
    require(set(ctx.models) == set(names), 'Modelset en variantlijst verschillen.')
    require(all(name in names for name in EQUAL_CHAINS), 'Een E4M3-keten ontbreekt.')
    require(all('direct_' + fmt in names for fmt in DIRECT_FORMATS), 'Directe referentie ontbreekt.')
    require(expected_n > 0, 'Onjuist verwacht aantal testbeelden.')
    if not synthetic_only:
        require(expected_n == EXPECTED_TEST_EXAMPLES, 'Een gebruikersproef mag geen testsubset gebruiken.')
    before = frozen_state(ctx.models)
    report.update(completed_examples=0, evaluation_complete=False, svhn_accuracy_measured=False,
                  synthetic_evaluation_only=bool(synthetic_only), expected_examples=expected_n)
    totals = {name: {'correct1': 0, 'correct5': 0, 'loss_sum': 0.0, 'seconds': 0.0} for name in names}
    arrays = {'sample_indices': [], 'labels': []}
    for name in names:
        arrays['pred_' + name] = []
        arrays['top5_' + name] = []
        arrays['logits_' + name] = []
    max_chain_difference = 0.0
    chain_equal_predictions = True
    chain_logits_close = True
    completed = 0
    batch_number = 0
    failed_batch = None
    full_files_written = False

    def save_arrays(filename):
        packed = {}
        for key, chunks in arrays.items():
            if chunks:
                packed[key] = np.concatenate(chunks, axis=0)
            elif key.startswith('logits_'):
                packed[key] = np.empty((0, 10), dtype=np.float32)
            elif key.startswith('top5_'):
                packed[key] = np.empty((0, 5), dtype=np.int16)
            else:
                packed[key] = np.empty((0,), dtype=np.int32 if key == 'sample_indices' else np.int16)
        with (out / filename).open('xb') as file:
            np.savez_compressed(file, **packed)
        return packed

    def direct_scores():
        return {fmt: (100.0 * totals['direct_' + fmt]['correct1'] / completed if completed else None)
                for fmt in DIRECT_FORMATS}

    log_file = (out / 'batch_metrics.jsonl').open('x', encoding='utf-8', newline='\n')
    try:
        with torch.inference_mode():
            for batch_number, (images, labels, indices) in enumerate(loader, 1):
                require(tuple(images.shape[1:]) == (3, 40, 40), 'Afwijkende invoervorm: verwacht 3x40x40.')
                require(images.shape[0] == labels.numel() == indices.numel(), 'Batchgrootten verschillen.')
                count = int(labels.numel())
                require(count > 0 and completed + count <= expected_n, 'Ongeldige of te grote testbatch.')
                cpu_labels = labels.detach().cpu().to(torch.int64).numpy()
                cpu_indices = indices.detach().cpu().to(torch.int64).numpy()
                require(np.isin(cpu_labels, np.arange(10)).all(), 'Testbatch bevat ongeldige labels.')
                require(np.array_equal(cpu_indices, np.arange(completed, completed + count)),
                        'Testbeelden staan niet in de oorspronkelijke volledige volgorde.')
                images = images.to(device, non_blocking=True)
                labels_device = labels.to(device, dtype=torch.int64, non_blocking=True)
                pending = {}
                failed_batch = {'batch': batch_number, 'completed_before_batch': completed,
                                'n': count, 'variants_completed': []}
                for name in names:
                    failed_batch['active_variant'] = name
                    _sync(torch, device)
                    started = time.perf_counter()
                    logits = ctx.models[name](images)
                    require(tuple(logits.shape) == (count, 10), 'Afwijkende logitsvorm: ' + name)
                    require(bool(torch.isfinite(logits).all()), 'Niet-eindige logits: ' + name)
                    loss_sum = float(F.cross_entropy(logits, labels_device, reduction='sum').item())
                    require(math.isfinite(loss_sum), 'Niet-eindige cross-entropy: ' + name)
                    pred = logits.argmax(dim=1)
                    top5 = logits.topk(5, dim=1, largest=True, sorted=True).indices
                    correct1 = int((pred == labels_device).sum().item())
                    correct5 = int(top5.eq(labels_device[:, None]).any(dim=1).sum().item())
                    _sync(torch, device)
                    seconds = time.perf_counter() - started
                    pending[name] = {
                        'correct1': correct1, 'correct5': correct5,
                        'loss_sum': loss_sum, 'seconds': seconds,
                        'pred': pred.cpu().numpy().astype(np.int16),
                        'top5': top5.cpu().numpy().astype(np.int16),
                        'logits': logits.cpu().numpy().astype(np.float32),
                    }
                    failed_batch['variants_completed'].append(name)
                first, second = (pending[name] for name in EQUAL_CHAINS)
                difference = float(np.max(np.abs(first['logits'] - second['logits'])))
                max_chain_difference = max(max_chain_difference, difference)
                equal_predictions = np.array_equal(first['pred'], second['pred'])
                close_logits = np.allclose(first['logits'], second['logits'], rtol=LOGIT_RTOL, atol=LOGIT_ATOL)
                chain_equal_predictions = chain_equal_predictions and equal_predictions
                chain_logits_close = chain_logits_close and close_logits
                require(equal_predictions and close_logits,
                        'De twee E4M3-ketens geven verschillende uitvoer; de meting wordt gestopt.')
                arrays['sample_indices'].append(cpu_indices.astype(np.int32))
                arrays['labels'].append(cpu_labels.astype(np.int16))
                records = []
                for name in names:
                    value = pending[name]
                    for field in ('correct1', 'correct5', 'loss_sum', 'seconds'):
                        totals[name][field] += value[field]
                    for field in ('pred', 'top5', 'logits'):
                        arrays[field + '_' + name].append(value[field])
                    records.append({'variant': name, 'correct1': value['correct1'],
                                    'correct5': value['correct5'], 'loss_sum': value['loss_sum'],
                                    'seconds': value['seconds']})
                completed += count
                report['completed_examples'] = completed
                log_file.write(json.dumps({'batch': batch_number, 'n': count,
                                           'first_index': int(cpu_indices[0]),
                                           'last_index': int(cpu_indices[-1]),
                                           'variants': records,
                                           'e4_chain_max_abs_logit_difference': difference},
                                          ensure_ascii=False, allow_nan=False) + '\n')
                log_file.flush()
                failed_batch = None
                if batch_number == 1 or batch_number % 25 == 0 or completed == expected_n:
                    log(f'Testbeelden: {completed}/{expected_n}; dertien afzonderlijke varianten, geen training.')
        require(completed == expected_n, f'Onvolledige testset: {completed}/{expected_n} voorbeelden.')
        current = frozen_state(ctx.models)
        state_equal = current == before
        report['frozen_model_check'] = {
            'status': 'PASS' if state_equal else 'FAIL',
            'all_parameters_and_buffers_unchanged': state_equal,
            'before': before, 'after': current,
            'optimizer_created': False, 'backward_called': False, 'bn_recalibrated': False,
        }
        report['chain_equality_check'] = {
            'status': 'PASS' if chain_equal_predictions and chain_logits_close else 'FAIL',
            'variants': list(EQUAL_CHAINS), 'separate_forward_passes': True,
            'predictions_exact': bool(chain_equal_predictions), 'logits_close': bool(chain_logits_close),
            'logit_atol': LOGIT_ATOL, 'logit_rtol': LOGIT_RTOL,
            'max_abs_logit_difference': max_chain_difference,
        }
        require(state_equal, 'Een bevroren modelparameter of buffer is tijdens evaluatie gewijzigd.')
        rows = _metric_rows(variants, totals, completed, direct_scores())
        packed = save_arrays('predictions.npz')
        _write_csv(out / 'metrics.csv', rows)
        full_files_written = True
        report['svhn_accuracy_measured'] = not synthetic_only
        reference_checks = {}
        reference_ok = True
        if strict_reference:
            require(np.array_equal(packed['sample_indices'], ctx.reference_predictions['sample_indices']),
                    'De testvolgorde verschilt van de bronrun.')
            require(np.array_equal(packed['labels'], ctx.reference_predictions['labels']),
                    'De testlabels verschillen van de bronrun.')
            for fmt in DIRECT_FORMATS:
                actual = packed['pred_direct_' + fmt]
                previous = ctx.reference_predictions[fmt]
                require(actual.shape == previous.shape, 'Onjuiste historische voorspellingsvorm: ' + fmt)
                mismatch = int(np.count_nonzero(actual != previous))
                observed = totals['direct_' + fmt]['correct1']
                historical = int(ctx.reference_metrics[fmt]['correct1'])
                ok = mismatch == 0 and observed == historical
                reference_ok = reference_ok and ok
                reference_checks[fmt] = {
                    'status': 'PASS' if ok else 'FAIL', 'prediction_mismatches': mismatch,
                    'new_correct1': observed, 'historical_correct1': historical,
                    'example_mismatch_indices': np.flatnonzero(actual != previous)[:20].tolist(),
                }
        else:
            require(synthetic_only, 'De gebruikersproef mag de historische controles niet overslaan.')
        report['direct_reference_check'] = {
            'status': 'PASS' if reference_ok else 'FAIL', 'strict_per_image_check': strict_reference,
            'formats': reference_checks, 'reference_epoch': 100,
            'scope': 'Synthetic fixture' if synthetic_only else 'Original epoch100 test predictions',
        }
        report['timing'] = {
            'per_variant_seconds': {name: totals[name]['seconds'] for name in names},
            'basis': 'Forward, hard CE and top-k metrics with device synchronization; includes first-batch warmup. Excludes data loading, model preparation, I/O and packing. Not a hardware benchmark.',
        }
        validation = {'status': 'PASS' if reference_ok else 'FAIL',
                      'n': completed, 'batches': batch_number, 'variant_count': len(names),
                      'coverage_complete_once_in_original_order': True,
                      'direct_reference_check': report['direct_reference_check'],
                      'chain_equality_check': report['chain_equality_check'],
                      'frozen_model_check': report['frozen_model_check']}
        write_json(out / 'evaluation_validation.json', validation)
        require(reference_ok,
                'Een directe controle reproduceert de oorspronkelijke voorspellingen niet. '
                'De metingen zijn bewaard, maar de vergelijking krijgt FAIL; zie evaluation_validation.json.')
        report['evaluation_complete'] = True
        for row in rows:
            log(f"{row['variant']}: {row['correct1']}/{completed} = {row['top1_percent']:.6f}% "
                f"(verschil met direct {row['target_format']}: {row['delta_direct_pp']:+.6f} procentpunt)")
        return rows
    except BaseException:
        if failed_batch is not None:
            write_json(out / 'failed_batch.json', failed_batch)
        if not full_files_written:
            save_arrays('predictions_partial.npz')
            _write_csv(out / 'partial_metrics.csv', _metric_rows(variants, totals, completed, direct_scores()))
        if 'frozen_model_check' not in report:
            try:
                after = frozen_state(ctx.models)
                report['frozen_model_check'] = {
                    'status': 'PASS' if after == before else 'FAIL',
                    'all_parameters_and_buffers_unchanged': after == before,
                    'before': before, 'after': after,
                }
            except BaseException as exc:
                report['frozen_model_check'] = {'status': 'FAIL', 'error': repr(exc)}
        if 'chain_equality_check' not in report:
            report['chain_equality_check'] = {
                'status': 'FAIL' if not chain_equal_predictions or not chain_logits_close else 'INCOMPLETE',
                'variants': list(EQUAL_CHAINS), 'separate_forward_passes': True,
                'predictions_exact_so_far': bool(chain_equal_predictions),
                'logits_close_so_far': bool(chain_logits_close),
                'max_abs_logit_difference': max_chain_difference,
            }
        raise
    finally:
        log_file.close()


def prepare_test_loader(modules, rt, args, ctx, out, report, log):
    import svhn_support as s
    started = time.perf_counter()
    reference = json.loads((ROOT / 'source_inputs' / 'dataset_manifest.json').read_text(encoding='utf-8'))
    expected = reference['files']['files']['test_32x32.mat']
    path = args.data_root.resolve() / 'test_32x32.mat'
    require(path.is_file(), 'SVHN-testbestand ontbreekt: ' + str(path) +
            '. Gebruik --data-root met de bestaande SVHN-map. Er wordt niets gedownload.')
    actual = s.hashes(path)
    require(all(actual[key] == expected[key] for key in ('md5', 'sha256', 'bytes')),
            'Het bestaande SVHN-testbestand wijkt af van de gecontroleerde bronrun en blijft ongewijzigd.')
    modules.data.data_paths['svhn'] = str(args.data_root.resolve())
    transform = modules.data.get_transform('svhn', 'val')
    require(repr(transform) == reference['transforms']['test'], 'SVHN-testtransform wijkt af van de bronrun.')
    test = modules.data.get_dataset('svhn', 'val', transform, download=False)
    require(test.split == 'test', 'Onjuiste SVHN-split.')
    selection = s.validate_dataset(test, EXPECTED_TEST_EXAMPLES, 'SVHN test')
    require(selection == reference['selection']['test'], 'SVHN-testlabels wijken af van de bronrun.')
    require(rt.np.array_equal(test.labels, ctx.reference_predictions['labels']),
            'Testlabels en opgeslagen epoch100-voorspellingen verschillen.')
    data_report = {'test_file': {'path': str(path), **actual}, 'selection': selection,
                   'transform': repr(transform), 'train_used': False, 'extra_used': False,
                   'dataset_downloaded': False, 'batch_size': 128, 'workers': 0,
                   'shuffle': False, 'pin_memory': True, 'drop_last': False}
    write_json(out / 'dataset_manifest.json', data_report)
    report.update(dataset=data_report, data_preparation_seconds=time.perf_counter() - started)
    log(f'DATA PASS: {len(test)} testbeelden; bronhash, labels en transform gecontroleerd.')
    return rt.torch.utils.data.DataLoader(s.IndexedDataset(test), batch_size=128, shuffle=False,
                                        num_workers=0, pin_memory=True, drop_last=False)


def feedback_bundle(out):
    files = sorted(path for path in out.rglob('*') if path.is_file()
                   and path.name not in {'feedback_bundle.zip', 'feedback_manifest.json'}
                   and '__pycache__' not in path.parts)
    manifest = {path.relative_to(out).as_posix(): {'sha256': sha256(path), 'bytes': path.stat().st_size}
                for path in files}
    write_json(out / 'feedback_manifest.json', manifest)
    bundle = out / 'feedback_bundle.zip'
    with ZipFile(bundle, 'x', compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files + [out / 'feedback_manifest.json']:
            archive.write(path, path.relative_to(out).as_posix())
    with ZipFile(bundle) as archive:
        require(archive.testzip() is None, 'Feedback-ZIP is beschadigd.')
    return bundle


def parse_args(argv=None):
    project = ROOT.parent.parent if ROOT.parent.name == 'software_checks' else Path.cwd()
    parser = argparse.ArgumentParser(description='Numerieke en post-hocproef: vijf MX-formaten, dertien varianten, geen training.')
    parser.add_argument('command', choices=['check', 'evaluate'])
    parser.add_argument('--data-root', type=Path, default=project / 'data' / 'svhn')
    parser.add_argument('--output-root', type=Path, default=project / 'mx_runs' / PACKAGE)
    parser.add_argument('--device', choices=['cuda', 'cuda:0', 'cpu'], default='cuda:0')
    parser.add_argument('--local-validation', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.local_validation and (args.command != 'check' or args.device != 'cpu'):
        parser.error('--local-validation is uitsluitend een interne CPU-check.')
    if args.device == 'cpu' and not args.local_validation:
        parser.error('De gebruikersproef vereist CUDA; er is geen automatische CPU-fallback.')
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.command == 'check' and args.device.startswith('cuda'):
        if os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in (':4096:8', ':16:8'):
            os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    out = (args.output_root / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + args.command)).resolve()
    out.mkdir(parents=True, exist_ok=False)
    log = Log(out / 'run.log')
    started = time.perf_counter()
    report = {'schema': 'mx-five-truncation-probe-report-v1', 'package': PACKAGE,
              'status': 'RUNNING', 'command': args.command,
              'started_at': datetime.now().astimezone().isoformat(), 'output_directory': str(out),
              'original_epoch': 100, 'completed_examples': 0, 'evaluation_complete': False,
              'svhn_accuracy_measured': False, 'training_performed': False,
              'bn_recalibration': False, 'activation_bits': 32, 'mx_block_size': 32,
              'warnings': [],
              'limitations': ['Frozen post-hoc conversion; not accuracy after truncation-aware training.',
                              'The target-format BatchNorm bank is retained without recalibration.',
                              'The two E4M3-to-E2M1 chains are evaluated independently but are not independent experiments.',
                              'Numerical FP32 convolutions; timing is not native MX hardware performance.',
                              'No route or scale factor is selected by maximizing test accuracy.']}
    grouped = {}
    exit_code = 1

    def warning_handler(message, category, filename, lineno, file=None, line=None):
        key = (category.__name__, str(message), str(filename), int(lineno))
        if key not in grouped:
            grouped[key] = {'category': key[0], 'message': key[1], 'file': key[2], 'line': key[3], 'count': 0}
            log('WAARSCHUWING (herhalingen worden geteld): ' + key[1])
        grouped[key]['count'] += 1

    try:
        with warnings.catch_warnings():
            warnings.simplefilter('always')
            warnings.showwarning = warning_handler
            log('RESULTATENMAP: ' + str(out))
            log('MX-TRUNCATIEPROEF: vijf directe controles, vijf omzettingen, drie volledige ketens; geen training.')
            manifest, reuse, source_metadata = verify_package()
            report.update(package_sha256=manifest, source_reuse=reuse, source_inputs=source_metadata,
                          interpreter=sys.executable)
            report['dependencies'] = dependencies(out, log, args.local_validation)
            import svhn_support as s
            import probe_support as support
            import test_truncation_numeric as numerical
            source, source_info = s.legacy.prepare_source(out)
            rt = s.runtime(20261009, args.device, strict=not args.local_validation)
            if args.local_validation:
                rt.torch.set_num_threads(2)
                rt.settings['torch_num_threads'] = 2
            modules = s.import_source(source)
            report.update(environment=rt.environment, execution_settings=rt.settings,
                          source=source_info, local_cpu_validation_only=bool(args.local_validation))
            log('Device: ' + rt.environment['device_name'])
            numeric_report = {}
            try:
                result = numerical.run_tests(str(rt.device), report=numeric_report)
                if result is not None and not numeric_report:
                    numeric_report.update(result)
            finally:
                write_json(out / 'numeric_report.json', numeric_report)
            report['numeric_checks'] = numeric_report
            require(numeric_report.get('status') == 'PASS', 'Numerieke controles melden geen PASS.')
            _write_csv(out / 'numerical_mapping.csv', numerical.mapping_rows())
            log('NUMERIEK PASS: vijf omzettingen, schaalgrenzen en beide E4M3-ketens gecontroleerd.')
            ctx = support.prepare_models(modules, rt.device, out, log)
            report.update(variants=ctx.variants, source_integrity=ctx.source_integrity,
                          source_run=ctx.source_report.get('output_directory'),
                          path_equivalence=ctx.path_equivalence)
            checks = support.check_models(ctx, rt.device, log)
            write_json(out / 'synthetic_model_checks.json', checks)
            report['synthetic_model_checks'] = checks
            require(checks.get('status') == 'PASS', 'Synthetische modelcontrole meldt geen PASS.')
            if args.command == 'evaluate':
                loader = prepare_test_loader(modules, rt, args, ctx, out, report, log)
                run_evaluation(ctx, loader, rt.device, out, report, log)
            else:
                report.update(synthetic_checks_only=True, dataset_downloaded=False)
                log('CHECK PASS: dertien modellen met synthetische invoer; geen SVHN-accuracy gemeten.')
            report['source_integrity_after'] = support.verify_source_unchanged(ctx)
            require(report['source_integrity_after'].get('status') == 'PASS',
                    'Controle van ongewijzigde bronnen meldt geen PASS.')
            for name, digest in source_info['workcopy_files_sha256'].items():
                require(sha256(source / name) == digest, 'Uitgevoerde auteurscode gewijzigd: ' + name)
            verify_package()
            report['source_and_package_unchanged'] = True
            report['status'], exit_code = 'PASS', 0
    except BaseException as exc:
        report['status'] = 'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAIL'
        report['error'], report['traceback'] = repr(exc), traceback.format_exc()
        exit_code = 130 if isinstance(exc, KeyboardInterrupt) else 1
        log(report['status'] + ': ' + str(exc))
        log(report['traceback'])
    finally:
        report['warnings'] = list(grouped.values())
        try:
            from notebook_support import write_notebook
            write_notebook(out)
            for name in ('README.md', 'PROTOCOL.md'):
                shutil.copy2(ROOT / name, out / (Path(name).stem + '_experiment.md'))
        except BaseException as exc:
            report['reporting_error'] = repr(exc)
            report['status'], exit_code = 'FAIL', 1
            log('RAPPORTAGE FAIL: ' + str(exc))
        report['ended_at'] = datetime.now().astimezone().isoformat()
        report['session_wall_seconds'] = time.perf_counter() - started
        log('EINDSTATUS: ' + report['status'])
        log.handle.close()
        write_json(out / 'warnings_summary.json', report['warnings'])
        write_json(out / 'report.json', report)
        bundle = feedback_bundle(out)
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
