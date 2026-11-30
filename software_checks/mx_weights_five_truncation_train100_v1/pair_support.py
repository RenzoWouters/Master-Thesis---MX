"""Offline comparison of two independently executed full hundred-epoch runs.

Only the standard library is used. Original run folders are read-only; the
comparison folder receives a documented compact copy of their evidence.
"""
from __future__ import annotations

import array
import ast
import copy
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import sys

ROOT = Path(__file__).resolve().parent
PACKAGE = 'mx_weights_five_truncation_train100_v1'
CONFIG_SCHEMA = 'mx-five-truncation-train100-protocol-v1'
TRACE_SCHEMA = 'mx-five-truncation-train100-trace-v1'
PAIR_SCHEMA = 'mx-five-truncation-train100-pair-v1'
END_EPOCH = 100
FORMATS = ('E4M3', 'E5M2', 'E2M3', 'E3M2', 'E2M1')
BITS = dict(zip(FORMATS, (8, 8, 6, 6, 4)))
RESULT_NOTEBOOK = 'MX_five_truncation_train100_resultaten.ipynb'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def safe_path(folder, name):
    # Reports produced on Windows may contain relative backslashes.
    relative = PurePosixPath(str(name).replace('\\', '/'))
    require(not relative.is_absolute() and '..' not in relative.parts
            and ':' not in str(relative) and bool(relative.parts), 'Ongeldig relatief bewijsbestand: ' + str(name))
    path = Path(folder).joinpath(*relative.parts)
    require(path.resolve().is_relative_to(Path(folder).resolve()), 'Bewijsbestand verlaat de resultaatmap: ' + str(name))
    return path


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
        require(abs(row['top1_percent'] - 100 * row['correct1'] / row['n']) < 1e-10
                and abs(row['top5_percent'] - 100 * row['correct5'] / row['n']) < 1e-10,
                'Accuracy wijkt af van teller/noemer.')
        require(row['objective_loss'] >= 0 and row['hard_ce'] >= 0, 'Negatieve cross-entropy.')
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


def expected_routes(arm):
    require(arm in ('A', 'B'), 'Onbekende arm.')
    return {'E4M3': ['E4M3'], 'E5M2': ['E5M2'], 'E2M3': ['E4M3', 'E2M3'],
            'E3M2': ['E4M3' if arm == 'A' else 'E5M2', 'E3M2'],
            'E2M1': ['E4M3', 'E2M3', 'E2M1']}


def expected_lr(epoch):
    require(1 <= epoch <= END_EPOCH, 'Epoch buiten de honderd-epochproef.')
    return 1e-3 if epoch <= 50 else (1e-4 if epoch <= 75 else (1e-5 if epoch <= 90 else 1e-6))


def complete_candidate(folder, arm):
    path = Path(folder) / 'report.json'
    if not path.is_file():
        return False
    try:
        report = read_json(path)
        config = report.get('config', {})
        return (report.get('package') == PACKAGE and report.get('command') == 'train'
                and report.get('arm') == arm and config.get('arm') == arm
                and config.get('schema') == CONFIG_SCHEMA and config.get('planned_epochs') == END_EPOCH
                and report.get('status') == 'PASS' and report.get('completed_epochs') == END_EPOCH
                and report.get('full_training_completed') is True
                and not report.get('synthetic_fixture_only', False))
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def select_runs(args):
    """Select explicit folders or exactly one eligible completed run per arm."""
    selected = {}
    collection = Path(args.output_root).resolve()
    for arm in ('A', 'B'):
        requested = getattr(args, 'run_' + arm.lower(), None)
        if requested is not None:
            folder = Path(requested).expanduser().resolve()
            require(folder.is_dir(), f'--run-{arm.lower()} vereist de resultaatmap, niet een ZIP of checkpoint: {folder}')
            require(complete_candidate(folder, arm),
                    f'De opgegeven map is geen geslaagde volledige training {arm} van dit pakket: {folder}')
            selected[arm] = folder
            continue
        candidates = sorted(p.resolve() for p in collection.iterdir()
                            if p.is_dir() and complete_candidate(p, arm)) if collection.is_dir() else []
        listed = '\n'.join('  ' + str(p) for p in candidates) or '  (geen gevonden)'
        require(len(candidates) == 1,
                f'Verwacht precies één volledige training {arm}; gevonden: {len(candidates)}. '
                f'Geef --run-{arm.lower()} expliciet op. Kandidaten:\n{listed}')
        selected[arm] = candidates[0]
    require(selected['A'] != selected['B'], 'A en B moeten afzonderlijke resultaatmappen zijn.')
    return selected


def read_order(path, coverage, expected_count, phase):
    """Read the writer's simple int32 NPY without importing NumPy or torch."""
    with Path(path).open('rb') as handle:
        require(handle.read(6) == b'\x93NUMPY', 'Geen NPY-datasetvolgorde: ' + str(path))
        version = handle.read(2)
        require(version in (b'\x01\x00', b'\x02\x00', b'\x03\x00'), 'Onbekende NPY-versie.')
        size = 2 if version == b'\x01\x00' else 4
        raw_length = handle.read(size)
        require(len(raw_length) == size, 'Afgebroken NPY-header.')
        header = ast.literal_eval(handle.read(int.from_bytes(raw_length, 'little')).decode(
            'utf-8' if version == b'\x03\x00' else 'latin1'))
        payload = handle.read()
    require(header.get('fortran_order') is False and header.get('shape') == (expected_count,)
            and header.get('descr') in ('<i4', '>i4', '=i4'), 'Onverwachte NPY-vorm of dtype.')
    require(len(payload) == 4 * expected_count and coverage['n'] == expected_count
            and coverage['complete_once'] is True, 'Onvolledige datasetdekking.')
    require(hashlib.sha256(payload).hexdigest() == coverage['order_sha256'],
            'De inhoud van de datasetvolgorde verschilt van het epochaudit.')
    values = array.array('i')
    require(values.itemsize == 4, 'Deze vergelijking verwacht een 32-bit Python array-int.')
    values.frombytes(payload)
    endian = header['descr'][0]
    if endian in ('<', '>') and (endian == '<') != (sys.byteorder == 'little'):
        values.byteswap()
    require(sorted(values) == list(range(expected_count)), 'Ontbrekende of dubbele sample-index.')
    if phase == 'test':
        require(all(value == index for index, value in enumerate(values)), 'Testvolgorde is niet vast.')


def validate_feedback_files(folder, manifest, info, arm):
    """Keep measurements strict while allowing the generated notebook to be saved.

    A notebook is a derived interactive view. Its original bytes stay recorded
    in the original feedback manifest; its current bytes are never executed or
    used to determine scores. This exception does not cover the package's
    notebook template, source code, reports, metrics, references or checkpoints.
    """
    require(isinstance(manifest, dict) and 'report.json' in manifest and 'training_history.json' in manifest,
            'Onvolledig bronfeedbackmanifest.')
    derivatives = {}
    for name, expected in manifest.items():
        if name == RESULT_NOTEBOOK:
            path = safe_path(folder, name)
            observed = info(name) if path.is_file() else None
            derivatives[name] = {'original_manifest_info': expected, 'observed_info': observed,
                'status': 'missing' if observed is None else ('unchanged' if observed == expected else 'changed'),
                'allowed_derived_notebook_exception': True,
                'used_for_scores_or_executed': False}
            continue
        require(info(name) == expected, 'Bronfeedbackbestand wijkt af: ' + arm + '/' + name)
    return derivatives


def validate_protocol(report, arm, allow_synthetic=False):
    # Importing run_train only loads stdlib; no runtime/CUDA is initialized.
    import run_train
    config = report['config']
    require(report.get('arm') == arm and config.get('arm') == arm, 'Armidentiteit wijkt af.')
    require(report.get('package') == PACKAGE and report.get('command') == 'train'
            and config.get('schema') == CONFIG_SCHEMA, 'Verkeerd trainingspakket of protocol.')
    require(report.get('status') == 'PASS' and report.get('completed_epochs') == END_EPOCH
            and report.get('full_training_completed') is True, 'Alle honderd epochs moeten voltooid zijn.')
    synthetic = bool(report.get('synthetic_fixture_only', False))
    require(not synthetic or allow_synthetic, 'Synthetische ontwikkelfixtures zijn geen onderzoeksruns.')
    expected = run_train.config(arm)
    if synthetic and allow_synthetic:
        for key in ('train_examples', 'test_examples', 'batch_size', 'pin_memory'):
            expected[key] = config[key]
    require(config == expected, 'Het opgeslagen trainingsprotocol wijkt af van deze pakketversie.')
    require(config['routes'] == expected_routes(arm), 'Onjuiste route voor arm ' + arm)
    require(all(type(config[key]) is int and config[key] > 0
                for key in ('train_examples', 'test_examples', 'batch_size')), 'Ongeldige dataomvang.')
    steps = math.ceil(config['train_examples'] / config['batch_size'])
    require(report['optimizer_steps'] == END_EPOCH * steps, 'Onjuist totaal aantal optimizerupdates.')
    return synthetic, steps


def validate_run(folder, arm, allow_synthetic=False):
    folder = Path(folder).resolve()
    report = read_json(folder / 'report.json')
    synthetic, steps = validate_protocol(report, arm, allow_synthetic)
    history = read_json(folder / 'training_history.json')
    require(history.get('schema') == TRACE_SCHEMA, 'Onbekende trainingsgeschiedenis.')
    require([e['epoch'] for e in history['epochs']] == list(range(1, END_EPOCH + 1)),
            'Onvolledige epochgeschiedenis in arm ' + arm)
    require(history['initialization_state_sha256'] == report['initialization_state_sha256']
            and history['initial_rng_sha256'] == report['initial_rng_sha256'],
            'Initialisatiebewijs verschilt tussen rapport en geschiedenis.')
    cache = {}
    def info(name):
        canonical = str(PurePosixPath(str(name).replace('\\', '/')))
        if canonical not in cache:
            file = safe_path(folder, canonical)
            require(file.is_file(), 'Bewijsbestand ontbreekt: ' + str(file))
            cache[canonical] = {'sha256': sha256(file), 'bytes': file.stat().st_size}
        return cache[canonical]

    manifest_file = folder / 'feedback_manifest.json'
    derivatives = {}
    if manifest_file.is_file():
        manifest = read_json(manifest_file)
        derivatives = validate_feedback_files(folder, manifest, info, arm)
        info('feedback_manifest.json')
    else:
        require(synthetic and allow_synthetic, 'Het volledige feedbackmanifest van de arm ontbreekt.')
        manifest = {}
    if not synthetic:
        current = read_json(ROOT / 'PACKAGE_SHA256.json')
        require(report['package_sha256'] == current and report.get('source_and_package_unchanged') is True,
                'Trainingscode verschilt van het huidige pakket of is gewijzigd.')
    for name, digest in report['source']['workcopy_files_sha256'].items():
        require(info('source_workcopy/' + name)['sha256'] == digest, 'Upstreambron is gewijzigd: ' + name)

    rows = read_metrics(folder / 'metrics.csv')
    keys = {(e, phase, f) for e in range(1, END_EPOCH + 1) for phase in ('train', 'test') for f in FORMATS}
    require(len(rows) == 1000 and {(r['epoch'], r['phase'], r['weight_format']) for r in rows} == keys,
            'Dubbele of ontbrekende metrics in arm ' + arm)
    require(rows == history['metrics'], 'Geaggregeerde metrics verschillen van de checkpointgeschiedenis.')
    for row in rows:
        c, name, phase = report['config'], row['weight_format'], row['phase']
        teachers = c['teacher_formats'][name] if phase == 'train' else []
        require(row['n'] == c[phase + '_examples'] and row['weight_bits'] == BITS[name]
                and row['activation_bits'] == 32 and row['loss_weight'] == 1.0,
                'Ongeldige dataomvang, precisie of losscoëfficiënt in metrics.')
        require(row['teacher_formats'] == '+'.join(teachers)
                and row['objective_type'] == ('soft_cross_entropy' if teachers else 'hard_cross_entropy'),
                'Onjuist trainingsdoel in metrics.')
        require(abs(row['lr'] - expected_lr(row['epoch'])) < 1e-15, 'Learningrate in metrics wijkt af.')

    for epoch in history['epochs']:
        number = epoch['epoch']
        require(abs(epoch['lr_used'] - expected_lr(number)) < 1e-15
                and epoch['optimizer_steps_total'] == number * steps, 'Onjuiste epochstappen of learningrate.')
        expected_artifacts = {f'{prefix}_epoch_{number:05d}.{extension}' for prefix, extension in (
            ('train_batches', 'jsonl'), ('test_batches', 'jsonl'), ('train_order', 'npy'),
            ('test_order', 'npy'), ('test_predictions', 'npz'), ('metrics', 'csv'),
            ('layer_updates', 'csv'))}
        expected_artifacts.add(f'epoch_audit_{number:05d}.json')
        require(set(epoch['artifact_hashes']) == expected_artifacts, 'Onvolledig epochauditbewijs.')
        for name, digest in epoch['artifact_hashes'].items():
            require(info(name)['sha256'] == digest, 'Epochbestand wijkt af: ' + arm + '/' + name)
        audit = read_json(folder / f'epoch_audit_{number:05d}.json')
        expected_audit = {key: value for key, value in epoch.items() if key != 'artifact_hashes'}
        require(audit == expected_audit, 'Epochaudit verschilt van trainingsgeschiedenis.')
        require(read_metrics(folder / f'metrics_epoch_{number:05d}.csv') == [r for r in rows if r['epoch'] == number],
                'Epochmetrics verschillen van geaggregeerde metrics.')
        for phase in ('train', 'test'):
            read_order(folder / f'{phase}_order_epoch_{number:05d}.npy', epoch[phase + '_coverage'],
                       report['config'][phase + '_examples'], phase)
            batches = math.ceil(report['config'][phase + '_examples'] / report['config']['batch_size'])
            phase_audit = epoch[phase + '_audit']
            expected_steps = steps if phase == 'train' else 0
            require(phase_audit['optimizer_steps_in_phase'] == expected_steps
                    and phase_audit['finite_gradient_checks'] == expected_steps
                    and phase_audit['detached_teacher_target_checks'] == 3 * expected_steps
                    and set(phase_audit['forward_calls']) == set(FORMATS)
                    and all(value == batches for value in phase_audit['forward_calls'].values()),
                    'Onvolledige forward/backward-audit.')
        bn, adam = epoch['bn_audit'], epoch['adam_audit']
        require(bn['all_counters_correct'] is True and len(bn['counts']) == 25
                and all(value == number * steps for value in bn['counts'].values()), 'Onjuiste BN-tellers.')
        require(adam['all_active_adam_steps_correct'] is True and adam['moments_fp32_finite'] is True
                and adam['active_parameter_tensors'] == 60, 'Onvolledige Adam-audit.')
        relative = f'checkpoints/epoch_{number:05d}.pt'
        require(epoch['checkpoint_relative'].replace('\\', '/') == relative, 'Onjuist checkpointpad.')
        digest = safe_path(folder, relative + '.sha256').read_text().strip()
        require(info(relative)['sha256'] == digest, 'Checkpointchecksum wijkt af: ' + relative)
        info(relative + '.sha256')

    require(set(report['exports']) == set(FORMATS), 'Onvolledige compacte exports.')
    for name in FORMATS:
        export = report['exports'][name]
        relative = f'exports/epoch00100_{name}.pt'
        require(export['file'].replace('\\', '/') == relative
                and export['decoded_weights_exact'] is True and export['synthetic_logits_close'] is True,
                'Onjuiste exportregistratie voor ' + name)
        require(info(relative) == {'sha256': export['sha256'], 'bytes': export['bytes']},
                'Exportbestand wijkt af: ' + name)
        marker = relative + '.sha256'
        require(safe_path(folder, marker).read_text().strip() == export['sha256'], 'Exportchecksum wijkt af.')
        info(marker)
    if not manifest:
        # Internal tiny fixtures have no completed feedback ZIP. This mode is
        # deliberately unavailable through compare_runs and select_runs.
        manifest = {file.relative_to(folder).as_posix(): info(file.relative_to(folder).as_posix())
                    for file in sorted(folder.rglob('*')) if file.is_file()
                    and '__pycache__' not in file.parts and not file.name.endswith('.pending.pt')}
    return {'folder': folder, 'report': report, 'history': history, 'metrics': rows,
            'manifest': manifest, 'verified_files': cache, 'synthetic': synthetic,
            'derived_notebook_exceptions': derivatives,
            'full_feedback_manifest_available': manifest_file.is_file()}


def validate_reference(reference_root):
    reference_root = Path(reference_root)
    identity = read_json(reference_root / 'REFERENCE_MANIFEST.json')
    require(identity.get('source_epoch') == END_EPOCH, 'Vergelijking vereist de directe honderd-epochreferentie.')
    for name in ('report.json', 'metrics.csv', 'training_history.json'):
        item = identity['files'][name]
        expected = item['sha256'] if isinstance(item, dict) else item
        require(sha256(reference_root / name) == expected, 'Historische referentie is gewijzigd: ' + name)
    report, history = read_json(reference_root / 'report.json'), read_json(reference_root / 'training_history.json')
    require(report['status'] == 'PASS' and report['completed_epochs'] == END_EPOCH
            and report['config']['planned_epochs'] == END_EPOCH
            and report['config']['truncation'] is False, 'Geen voltooide directe honderd-epochreferentie.')
    require([e['epoch'] for e in history['epochs']] == list(range(1, END_EPOCH + 1)),
            'Historische epochgeschiedenis onvolledig.')
    rows = read_metrics(reference_root / 'metrics.csv')
    keys = {(e, phase, f) for e in range(1, END_EPOCH + 1) for phase in ('train', 'test') for f in FORMATS}
    require(len(rows) == 1000 and {(r['epoch'], r['phase'], r['weight_format']) for r in rows} == keys
            and rows == history['metrics'], 'Historische metrics onvolledig of inconsistent.')
    require(all(row['n'] == report['config'][row['phase'] + '_examples'] for row in rows),
            'Historische accuracynoemer wijkt af.')
    return {'report': report, 'history': history, 'metrics': rows, 'identity': identity}


def audit_runs(run_a, run_b, reference_root=None, allow_synthetic=False):
    """Validate complete sources without writing; synthetic mode is test-only."""
    reference_root = ROOT / 'reference_direct100' if reference_root is None else Path(reference_root)
    sources = {arm: validate_run(folder, arm, allow_synthetic) for arm, folder in [('A', run_a), ('B', run_b)]}
    reports = {arm: source['report'] for arm, source in sources.items()}
    histories = {arm: source['history'] for arm, source in sources.items()}
    a, b = reports['A'], reports['B']
    checks = {
        'arm_labels_correct': a['arm'] == 'A' and b['arm'] == 'B',
        'both_arms_completed': all(r['completed_epochs'] == END_EPOCH for r in reports.values()),
        'same_initialization_state': a['initialization_state_sha256'] == b['initialization_state_sha256'],
        'same_initial_rng': a['initial_rng_sha256'] == b['initial_rng_sha256'],
        'same_protocol_except_E3M2_route': normalized_config(a['config']) == normalized_config(b['config']),
        'same_environment': a['environment'] == b['environment'],
        'same_execution_settings': a['execution_settings'] == b['execution_settings'],
        'same_dataset': a['dataset_selection'] == b['dataset_selection']
            and a['dataset_files']['files'] == b['dataset_files']['files'],
        'same_transforms': a['transforms'] == b['transforms'],
        'same_source': a['source']['workcopy_files_sha256'] == b['source']['workcopy_files_sha256'],
        'expected_routes': all(r['config']['routes'] == expected_routes(arm) for arm, r in reports.items()),
        'same_package': a.get('package_sha256') == b.get('package_sha256'),
        'expected_training_protocol': True, 'full_epoch_evidence_verified': True,
        'metric_history_agreement': True, 'expected_training_counts_lr_schedule': True,
    }
    epochs = []
    for ea, eb in zip(histories['A']['epochs'], histories['B']['epochs']):
        epochs.append({'epoch': ea['epoch'],
            'train_order_match': ea['train_coverage']['order_sha256'] == eb['train_coverage']['order_sha256'],
            'test_order_match': ea['test_coverage']['order_sha256'] == eb['test_coverage']['order_sha256'],
            'rng_start_match': ea['rng_start_sha256'] == eb['rng_start_sha256'],
            'rng_end_match': ea['rng_end_sha256'] == eb['rng_end_sha256']})
    checks['same_train_test_orders'] = all(e['train_order_match'] and e['test_order_match'] for e in epochs)
    checks['same_epoch_rng_states'] = all(e['rng_start_match'] and e['rng_end_match'] for e in epochs)
    reference = validate_reference(reference_root)
    rr, rh = reference['report'], reference['history']
    ref_endpoint = {r['weight_format']: r for r in reference['metrics'] if r['epoch'] == END_EPOCH and r['phase'] == 'test'}
    endpoint = {arm: {r['weight_format']: r for r in source['metrics'] if r['epoch'] == END_EPOCH and r['phase'] == 'test'}
                for arm, source in sources.items()}
    denominators_match = all(endpoint[arm][f]['n'] == ref_endpoint[f]['n'] for arm in sources for f in FORMATS)
    require(denominators_match or (allow_synthetic and all(s['synthetic'] for s in sources.values())),
            'Nieuwe runs en historische referentie gebruiken verschillende testnoemers.')
    comparison = []
    if denominators_match:
        for name in FORMATS:
            left, right, old = endpoint['A'][name], endpoint['B'][name], ref_endpoint[name]
            comparison.append({'weight_format': name, 'epoch': END_EPOCH, 'n': left['n'],
                'direct100_correct1': old['correct1'], 'direct100_top1_percent': old['top1_percent'],
                'A_correct1': left['correct1'], 'A_top1_percent': left['top1_percent'],
                'B_correct1': right['correct1'], 'B_top1_percent': right['top1_percent'],
                'A_minus_direct100_pp': left['top1_percent'] - old['top1_percent'],
                'B_minus_direct100_pp': right['top1_percent'] - old['top1_percent'],
                'B_minus_A_pp': right['top1_percent'] - left['top1_percent']})
    historical = {
        'role': 'historical direct five-format hundred-epoch reference; not a new training arm',
        'same_initialization_state': rr['initialization_state_sha256'] == a['initialization_state_sha256'],
        'same_environment': rr['environment'] == a['environment'],
        'same_execution_settings': rr['execution_settings'] == a['execution_settings'],
        'same_dataset_selection': rr['dataset_selection'] == a['dataset_selection'],
        'same_dataset_files': rr['dataset_files']['files'] == a['dataset_files']['files'],
        'same_transforms': rr['transforms'] == a['transforms'],
        'same_accuracy_denominators': denominators_match,
        'same_train_test_orders': all(old['train_coverage']['order_sha256'] == new['train_coverage']['order_sha256']
            and old['test_coverage']['order_sha256'] == new['test_coverage']['order_sha256']
            for old, new in zip(rh['epochs'], histories['A']['epochs'])),
        'note': 'Historical differences are visible context; they do not invalidate controlled A/B pairing.',
    }
    pair = {'schema': PAIR_SCHEMA, 'status': 'PASS' if all(checks.values()) else 'FAIL',
            'endpoint_epoch': END_EPOCH, 'synthetic_fixture_only': any(s['synthetic'] for s in sources.values()),
            'arms': {arm: {'status': r['status'], 'completed_epochs': r['completed_epochs'],
                          'optimizer_steps': r['optimizer_steps'],
                          'initialization_state_sha256': r['initialization_state_sha256'],
                          'initial_rng_sha256': r['initial_rng_sha256']}
                     for arm, r in reports.items()},
            'checks': checks, 'epoch_pairs': epochs, 'historical_reference_compatibility': historical,
            'derived_notebook_exceptions': {arm: source['derived_notebook_exceptions'] for arm, source in sources.items()},
            'comparison': comparison,
            'limitations': ['One fixed seed per arm; no independent-seed uncertainty estimate.',
                'Same RNG streams do not guarantee bit-identical CUDA numerical execution or resume.',
                'Only E3M2 routing differs directly; shared gradients may affect every format.',
                'Offline comparison validates stored evidence; it does not run new SVHN inference.',
                'Final checkpoint contents are preserved; this stdlib audit checks their hashes, not torch deserialization.']}
    return pair, sources


def omission_reason(name):
    relative = PurePosixPath(name)
    if relative.parts[0] == 'checkpoints' and relative.name not in ('epoch_00100.pt', 'epoch_00100.pt.sha256'):
        return 'Earlier checkpoints remain in the complete original arm folder and feedback bundle.'
    if relative.name.startswith(('train_batches_epoch_', 'test_batches_epoch_')) and relative.suffix == '.jsonl':
        return 'Per-minibatch logs remain in the complete original arm folder and feedback bundle.'
    if relative.parts[0] == 'reference_direct100':
        return 'The immutable reference is included once at the comparison root.'
    if relative.suffix == '.ipynb':
        return 'One comparison notebook is generated at the comparison root.'
    if relative.name == 'feedback_manifest.json':
        return 'The original manifest is retained as original_feedback_manifest.json.'
    if relative.suffix == '.zip':
        return 'Nested ZIP archives are omitted; original files are retained separately.'
    return None


def copy_compact_sources(sources, out):
    out = Path(out).resolve()
    evidence = {'schema': 'mx-five-truncation-train100-comparison-sources-v1', 'endpoint_epoch': END_EPOCH,
                'source_mutations_performed': False, 'arms': {}}
    for arm, source in sources.items():
        folder = source['folder']
        require(not out.is_relative_to(folder) and not folder.is_relative_to(out),
                'Vergelijkingsmap moet buiten beide oorspronkelijke trainingsmappen liggen.')
        target = out / 'arms' / arm
        target.mkdir(parents=True, exist_ok=False)
        copied, omitted = {}, {}
        for name, info in sorted(source['manifest'].items()):
            reason = omission_reason(name)
            if reason is not None:
                omitted[name] = {**info, 'reason': reason}
                continue
            old, new = safe_path(folder, name), safe_path(target, name)
            new.parent.mkdir(parents=True, exist_ok=True)
            require(not new.exists(), 'Dubbele compactkopie: ' + str(new))
            shutil.copy2(old, new)
            require(new.stat().st_size == info['bytes'] and sha256(new) == info['sha256'],
                    'Compactkopie wijkt af: ' + arm + '/' + name)
            copied[name] = {**info, 'destination': new.relative_to(out).as_posix()}
        original_manifest = folder / 'feedback_manifest.json'
        if original_manifest.is_file():
            new = target / 'original_feedback_manifest.json'
            shutil.copy2(original_manifest, new)
            actual = {'sha256': sha256(new), 'bytes': new.stat().st_size}
            require(actual == source['verified_files']['feedback_manifest.json'], 'Bronmanifest is intussen gewijzigd.')
            copied['feedback_manifest.json'] = {**actual, 'destination': new.relative_to(out).as_posix()}
        evidence['arms'][arm] = {'source_directory': str(folder), 'source_report_sha256': sha256(folder / 'report.json'),
            'complete_feedback_manifest_available': source['full_feedback_manifest_available'],
            'derived_notebook_exceptions': source['derived_notebook_exceptions'],
            'verified_source_files': len(source['verified_files']),
            'copied_files': copied, 'omitted_files': omitted,
            'copied_bytes': sum(x['bytes'] for x in copied.values()),
            'omitted_bytes': sum(x['bytes'] for x in omitted.values())}
    write_json(out / 'comparison_sources.json', evidence)
    write_json(out / 'bundle_scope.json', {
        'schema': 'mx-five-truncation-train100-compact-comparison-v1', 'compact': True,
        'new_training_performed': False, 'new_SVHN_inference_performed': False,
        'contains': ['both complete metric histories', 'all saved test predictions and train/test sample orders',
                     'all epoch audits and per-epoch metric/layer-update tables',
                     'five compact exports per arm', 'final epoch100 checkpoint and checksum per arm',
                     'source code workcopies and provenance', 'one immutable direct100 reference'],
        'omits': ['checkpoints1..99', 'per-minibatch JSONL logs', 'nested feedback ZIPs', 'duplicate reference/notebooks'],
        'omission_hashes': 'comparison_sources.json',
        'derived_notebook_policy': 'Only the generated root result notebook may differ or be missing; original and observed hashes are recorded. It is not executed or used for scores.',
        'not_a_resume_source': True,
        'keep_original_arm_folders_and_feedback_bundles': True})
    return evidence


def compare_runs(args, out, report, log):
    """Public offline operation called by run_train.py; never starts training."""
    out = Path(out)
    pair = {'schema': PAIR_SCHEMA, 'status': 'FAIL', 'endpoint_epoch': END_EPOCH,
            'arms': {}, 'checks': {}, 'epoch_pairs': [], 'comparison': []}
    try:
        selected = select_runs(args)
        report['source_runs'] = {arm: str(folder) for arm, folder in selected.items()}
        for arm, folder in selected.items():
            log(f'GESELECTEERD {arm}: {folder}')
        pair, sources = audit_runs(selected['A'], selected['B'])
        require(pair['status'] == 'PASS', 'A/B-controles mislukt: ' + ', '.join(k for k, v in pair['checks'].items() if not v))
        write_csv(out / 'paired_metrics.csv', [{'arm': arm, **row} for arm in ('A', 'B') for row in sources[arm]['metrics']])
        write_csv(out / 'pair_comparison.csv', pair['comparison'])
        evidence = copy_compact_sources(sources, out)
        report.update(completed_epochs_per_arm=END_EPOCH, pairing_checks=pair['checks'],
                      comparison_only=True, new_training_performed=False, svhn_accuracy_measured=False,
                      stored_SVHN_accuracy_compared=True, compact_comparison_bundle=True,
                      source_warning_groups={arm: sources[arm]['report'].get('warnings', []) for arm in ('A', 'B')})
        pair['compact_evidence'] = {arm: {'copied_files': len(entry['copied_files']),
                                        'omitted_files': len(entry['omitted_files']),
                                        'copied_bytes': entry['copied_bytes'], 'omitted_bytes': entry['omitted_bytes']}
                                    for arm, entry in evidence['arms'].items()}
        log('VERGELIJKING PASS: twee afzonderlijke volledige honderd-epochtrainingen en alle A/B-controles.')
        for row in pair['comparison']:
            log(f"Epoch 100 {row['weight_format']}: A {row['A_top1_percent']:.6f}% | "
                f"B {row['B_top1_percent']:.6f}% | direct100 {row['direct100_top1_percent']:.6f}%")
        return pair
    except BaseException as exc:
        pair['status'], pair['error'] = 'FAIL', repr(exc)
        raise
    finally:
        write_json(out / 'paired_report.json', pair)
