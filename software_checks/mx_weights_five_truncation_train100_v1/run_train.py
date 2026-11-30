"""Separate 100-epoch truncation-QAT arms with guarded same-arm resume.

All heavy imports are inside main's error handling: a missing torch dependency
must still produce a feedback bundle and a final global FAIL in the terminal.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
import warnings
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PACKAGE = 'mx_weights_five_truncation_train100_v1'
END_EPOCH = 100


def config(arm='A'):
    require(arm in ('A', 'B'), 'Onbekende proefarm.')
    routes = {
        'E4M3': ['E4M3'], 'E5M2': ['E5M2'],
        'E2M3': ['E4M3', 'E2M3'],
        'E3M2': ['E4M3' if arm == 'A' else 'E5M2', 'E3M2'],
        'E2M1': ['E4M3', 'E2M3', 'E2M1'],
    }
    formats = ['E4M3', 'E5M2', 'E2M3', 'E3M2', 'E2M1']
    return {
        'schema': 'mx-five-truncation-train100-protocol-v1', 'package': PACKAGE, 'mode': 'joint',
        'arm': arm, 'routes': routes,
        'weight_formats': formats, 'element_bits': dict(zip(formats, [8, 8, 6, 6, 4])),
        'activation_bits': 32, 'mx_block_size': 32, 'mx_scale_format': 'E8M0',
        'weight_preprocess': 'original G(W)=tanh(W)/max(abs(tanh(W)))*mean(abs(W)).detach(), with zero guard',
        'quantization_source': 'E4M3/E5M2 directly from current G(W); lower formats by fixed integer-code routes',
        'scale_emax_subtracted': dict(zip(formats, [8, 15, 2, 4, 2])),
        'scale_rule': 'floor(log2(block_amax))-format_emax; clip[-127,127]; zero block exponent0',
        'scale_grouping': 'within Cout over flattened Cin*Kh*Kw; positive zero padding to B32',
        'rounding': 'nearest ties-to-even, finite saturation; reject non-finite input',
        'fp32_scalar_subnormals': 'flush to signed zero; local MX subnormals supported',
        'truncation': True, 'mantissa_truncation': True, 'exponent_truncation': True,
        'shared_scale_compensation': True, 'learned_shared_scale': False,
        'scale_offsets_by_step': {'E4M3->E2M3': 6, 'E2M3->E2M1': 0,
                                  'E4M3->E3M2': 4, 'E5M2->E3M2': 11},
        'source_scale_rule': 'direct root block scale; target inherits source plus fixed step offset; clip[-127,127]; all-zero target block exponent0',
        'master_dtype': 'float32', 'gradient_dtype': 'float32', 'adam_moments_dtype': 'float32',
        'ste_policy': 'one identity STE across complete root-encode-and-truncate route; original G(W) derivative retained',
        'training_mode_order': formats, 'test_mode_order': ['E2M1', 'E2M3', 'E3M2', 'E4M3', 'E5M2'],
        'teacher_formats': {'E4M3': [], 'E5M2': [], 'E2M3': ['E4M3'],
                            'E3M2': ['E5M2'], 'E2M1': ['E2M3', 'E3M2']},
        'teacher_mixture_weights': {'E2M1': [0.5, 0.5]},
        'teacher_mixture_domain': 'post-softmax probabilities, detached',
        'temperature': 1.0, 'loss_weights': {f: 1.0 for f in formats}, 'loss_reduction': 'sum',
        'loss_batch_reduction': 'mean', 'extra_hard_student_loss': False,
        'passes_per_training_batch': 5, 'optimizer_steps_per_training_batch': 1,
        'extra_FP32_teacher_forward': False,
        'bn_bank_mapping': {f: f for f in formats},
        'bn_original_bank_mapping': dict(zip(formats, ['8', '1', '32', '2', '4'])),
        'legacy_abits_and_wbits': 32, 'bn_active_banks_per_layer': 5,
        'dataset': 'svhn', 'train_split': 'train', 'test_split': 'test', 'extra_used': False,
        'train_examples': 73257, 'test_examples': 26032, 'validation_examples': 0,
        'model': 'svhnq', 'expand': 2, 'parameters': 132954,
        'initialization_policy': 'fresh seed20261009 independently in each arm; only explicit same-arm full100 resume',
        'seed': 20261009, 'planned_epochs': 100, 'reference_schedule_epochs': 100,
        'primary_endpoint': 'epoch100, all five formats from one joint checkpoint',
        'checkpoint_selection_on_test': False,
        'batch_size': 128, 'optimizer': 'adam', 'lr': 0.001, 'weight_decay': 0.0,
        'scheduler_milestones': [50, 75, 90], 'scheduler_gamma': 0.1,
        'workers': 0, 'pin_memory': True, 'drop_last': False, 'train_shuffle': True,
        'test_shuffle': False, 'image_shape': [3, 40, 40],
        'backend_policy': 'original cudnn.benchmark=True; no AMP/compile or TF32 override',
        'rng_policy': 'global upstream streams; sequential dropout draws per format',
        'export_policy': 'five route-derived exports at epoch100; all five BN banks retained',
        'resume_policy': 'same full100 package and arm only; completed epochs1..99; no pilot warmstart; new output directory',
        'scope': 'fixed-endpoint weight-only numerical emulation; no native MX or hardware performance claim',
    }


def learning_rate_for_epoch(epoch, c=None):
    """Learning rate used during an epoch; scheduler steps AFTER evaluation."""
    require(type(epoch) is int and 1 <= epoch <= END_EPOCH, 'Ongeldig referentie-epoch.')
    c = config() if c is None else c
    decays = sum(epoch > milestone for milestone in c['scheduler_milestones'])
    return float(c['lr']) * float(c['scheduler_gamma']) ** decays


def write_json(path, data):
    with Path(path).open('x', encoding='utf-8', newline='\n') as file:
        json.dump(data, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write('\n')


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b''): value.update(block)
    return value.hexdigest()


def require(condition, message):
    if not condition: raise RuntimeError(message)


class Log:
    def __init__(self, path): self.handle = path.open('x', encoding='utf-8', newline='\n')
    def __call__(self, text):
        print(text, flush=True)
        self.handle.write(text + '\n'); self.handle.flush()


def verify_package():
    manifest = json.loads((ROOT / 'PACKAGE_SHA256.json').read_text(encoding='utf-8'))
    for name, digest in manifest.items():
        require(sha256(ROOT / name) == digest, 'Pakketbestand wijkt af: ' + name)
    reuse = json.loads((ROOT / 'REUSE_MANIFEST.json').read_text(encoding='utf-8'))
    for name, digest in reuse['byte_identical_files'].items():
        require(sha256(ROOT / name) == digest, 'Hergebruikte bron gewijzigd: ' + name)
    return manifest, reuse


def dependencies(out, log, local_validation=False):
    if local_validation:
        log('LOKALE CPU-VALIDATIE: geen gebruikersomgeving of SVHN-training.')
        return {'scope': 'internal CPU check; strict user-version and pip-check gates not exercised'}
    for verb in ('freeze', 'check'):
        result = subprocess.run([sys.executable, '-m', 'pip', verb], capture_output=True,
                                text=True, encoding='utf-8', errors='replace')
        (out / ('pip_' + verb + '.txt')).write_text(result.stdout + result.stderr, encoding='utf-8')
        require(result.returncode == 0, f'pip {verb} mislukt; zie pip_{verb}.txt. Er wordt niets geïnstalleerd.')
    log('Afhankelijkheden: pip check geslaagd.')
    return {'pip_freeze': 'PASS', 'pip_check': 'PASS'}


def create_context(args, out, report, log):
    arm = args.arm or 'A'
    manifest, reuse = verify_package()
    report.update(config=config(arm), package_sha256=manifest, source_reuse=reuse, interpreter=sys.executable)
    report['dependencies'] = dependencies(out, log, args.local_validation)
    import svhn_support as s
    import truncation_adapter as a
    import joint_support as t
    require({k: list(v) for k, v in a.routes_for_arm(arm).items()} == report['config']['routes'],
            'Runner- en adapterroutes verschillen.')
    source, source_info = s.legacy.prepare_source(out)
    report['source'] = source_info
    rt = s.runtime(report['config']['seed'], args.device, strict=not args.local_validation)
    if args.local_validation:
        rt.torch.set_num_threads(2)
        rt.settings['torch_num_threads'] = rt.torch.get_num_threads()
    modules = s.import_source(source)
    report.update(environment=rt.environment, execution_settings=rt.settings,
                  local_cpu_validation_only=bool(args.local_validation))
    log('Device: ' + rt.environment['device_name'])
    return SimpleNamespace(rt=rt, s=s, a=a, t=t, modules=modules, source=source, source_info=source_info,
                           c=report['config'], report=report, manifest=manifest)


def run_check(ctx, out, log):
    import test_truncation_numeric
    import test_truncation_joint
    report = ctx.report
    report.update(synthetic_checks_only=True, dataset_downloaded=False, svhn_accuracy_measured=False)
    numerical, joint = {}, {}
    try:
        test_truncation_numeric.run_tests(str(ctx.rt.device), report=numerical)
    finally:
        write_json(out / 'truncation_numeric_report.json', numerical)
    report['numerical_checks'] = numerical
    log('NUMERIEK PASS: bitconversies, schaalcorrecties en onafhankelijke referentie gecontroleerd.')
    try:
        test_truncation_joint.run_tests(ctx.modules, ctx.rt, ctx.source, log, checks=joint)
    finally:
        write_json(out / 'joint_check_report.json', joint)
    report['synthetic_training_checks'] = joint
    verify_unchanged(ctx)
    log('CHECK PASS: beide truncatieroutes, STE, vijf formaatverliezen en export gecontroleerd.')
    log('Deze check gebruikt synthetische invoer; er is geen SVHN-accuracy gemeten.')


def prepare_training(ctx, args, out, log):
    rt, s, c = ctx.rt, ctx.s, ctx.c
    torch, modules = rt.torch, ctx.modules
    start = time.perf_counter()
    info = s.ensure_dataset(args.data_root.resolve(), modules.data.SVHNMIX, args.download, log)
    modules.data.data_paths['svhn'] = str(args.data_root.resolve())
    train_tf = modules.data.get_transform('svhn', 'train')
    test_tf = modules.data.get_transform('svhn', 'val')
    train = modules.data.get_dataset('svhn', 'train', train_tf, download=False)
    test = modules.data.get_dataset('svhn', 'val', test_tf, download=False)
    require(train.split == 'train' and test.split == 'test', 'Onverwachte SVHN-splits.')
    selection = {'train': s.validate_dataset(train, c['train_examples'], 'SVHN train'),
                 'test': s.validate_dataset(test, c['test_examples'], 'SVHN test'), 'extra_used': False}
    transforms = {'train': repr(train_tf), 'test': repr(test_tf)}
    ctx.report.update(dataset_files=info, dataset_selection=selection, transforms=transforms,
                      data_preparation_seconds=time.perf_counter() - start,
                      synthetic_checks_only=False, svhn_accuracy_measured=False)
    write_json(out / 'dataset_manifest.json', {'files': info, 'selection': selection, 'transforms': transforms})
    ctx.loaders = {
        phase: s.TrackedLoader(torch.utils.data.DataLoader(s.IndexedDataset(data),
            batch_size=c['batch_size'], shuffle=(phase == 'train'), num_workers=c['workers'],
            pin_memory=c['pin_memory'], drop_last=False))
        for phase, data in [('train', train), ('test', test)]}
    ctx.model = ctx.t.build_model(modules, 'joint', rt.device, arm=c['arm'])
    require(sum(p.numel() for p in ctx.model.parameters()) == c['parameters'], 'Modelparameteraantal wijkt af.')
    ctx.optimizer = modules.optimizer.get_optimizer_config(ctx.model, 'adam', c['lr'], c['weight_decay'])
    ctx.scheduler = modules.optimizer.get_lr_scheduler('adam', ctx.optimizer, c['scheduler_milestones'])
    ctx.contract = {'config': c, 'environment': rt.environment, 'settings': rt.settings,
                    'source_files': ctx.source_info['workcopy_files_sha256'],
                    'package_sha256': ctx.manifest, 'data_files': info['files'],
                    'dataset_selection': selection, 'transforms': transforms, 'synthetic_fixture_only': False}
    ctx.report['contract_sha256'] = rt.core.json_digest(ctx.contract)
    log(f'DATA PASS: {len(train)} trainbeelden en {len(test)} testbeelden; geen extra-split.')
    log(f'Per epoch: {len(ctx.loaders["train"])} optimizerupdates; vijf gewichtsmodi per minibatch.')


def copy_resume_evidence(state, checkpoint, out, core):
    """Bring immutable earlier same-arm full100 evidence into the new run, never edit it."""
    previous = checkpoint.parent.parent
    copied = []
    for epoch in state['trace']['epochs']:
        for relative, digest in epoch['artifact_hashes'].items():
            source, destination = previous / relative, out / relative
            require(source.is_file() and sha256(source) == digest, 'Ontbrekende/afwijkende hervatdata: ' + str(source))
            require(not destination.exists(), 'Dubbele hervatbestemming.')
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            copied.append(relative)
        relative = epoch['checkpoint_relative']
        source, destination = previous / relative, out / relative
        marker = source.with_suffix(source.suffix + '.sha256')
        require(source.is_file() and marker.is_file() and sha256(source) == marker.read_text().strip(),
                'Ouder trainingscheckpoint ontbreekt of wijkt af: ' + str(source))
        destination.parent.mkdir(parents=True, exist_ok=True)
        require(not destination.exists(), 'Checkpointbestemming bestaat al.')
        shutil.copy2(source, destination)
        shutil.copy2(marker, destination.with_suffix(destination.suffix + '.sha256'))
    return {'source_checkpoint': str(checkpoint), 'source_checkpoint_sha256': core.file_sha256(checkpoint),
            'copied_immutable_artifacts': copied}


def rng_digest(core, device):
    """Hash captured RNG values without drawing numbers or serializing a ZIP."""
    def normalize(value):
        if hasattr(value, 'detach'):
            cpu = value.detach().cpu().contiguous()
            return {'dtype': str(cpu.dtype), 'shape': list(cpu.shape),
                    'bytes_sha256': hashlib.sha256(cpu.numpy().tobytes()).hexdigest()}
        if isinstance(value, dict):
            return {str(k): normalize(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [normalize(v) for v in value]
        return value
    return core.json_digest(normalize(core.capture_rng({}, device)))


def run_epochs(ctx, args, out, log):
    rt, s, t, c = ctx.rt, ctx.s, ctx.t, ctx.c
    core, torch = rt.core, rt.torch
    trace = {'schema': 'mx-five-truncation-train100-trace-v1', 'metrics': [], 'epochs': [], 'layer_updates': [],
             'initialization_state_sha256': s.legacy.state_digest(ctx.model.state_dict()), 'run_history': []}
    completed, total_steps = 0, 0
    trace['initial_rng_sha256'] = rng_digest(core, rt.device)
    if args.resume:
        checkpoint = args.resume.resolve()
        state = core.load_verified(checkpoint)
        require(state['contract']['config']['schema'] == c['schema'], 'Alleen dezelfde truncatietraining van 100 epochs kan hervatten; geen pilotcheckpoint.')
        require(state['contract']['config'].get('arm') == c['arm'],
                'Hervatten mag uitsluitend binnen dezelfde arm; A en B zijn afzonderlijke trainingen.')
        completed = int(state['completed_epoch'])
        require(1 <= completed < END_EPOCH, 'Hervatten vereist een voltooid trainings-epoch1..99; geen pilot, oude of voltooide run.')
        require(args.stop_after_epoch > completed, 'Stop-epoch moet na het hervatcheckpoint liggen.')
        ctx.report['resume_checks'] = core.restore_checkpoint(state, ctx.model, ctx.optimizer, ctx.scheduler,
                                                               {}, rt.device, ctx.contract)
        ctx.report['resume_evidence'] = copy_resume_evidence(state, checkpoint, out, core)
        trace = copy.deepcopy(state['trace'])
        total_steps = int(state['optimizer_steps'])
        require(total_steps == completed * len(ctx.loaders['train']), 'Hervat-stapteller klopt niet.')
        log(f'HERVAT: epochs1..{completed} overgenomen; eerstvolgend epoch {completed + 1}.')
    trace['run_history'].append({'output_directory': str(out), 'start_completed_epoch': completed})
    ctx.trace = trace
    ctx.report['completed_epochs'] = completed
    ctx.report['initialization_state_sha256'] = trace['initialization_state_sha256']
    require(isinstance(trace.get('initial_rng_sha256'), str) and len(trace['initial_rng_sha256']) == 64,
            'Initieel RNG-bewijs ontbreekt in de trainingsgeschiedenis.')
    ctx.report['initial_rng_sha256'] = trace['initial_rng_sha256']
    stop = {'requested': False}
    def on_interrupt(signum, frame):
        if stop['requested']: raise KeyboardInterrupt('Tweede Ctrl+C: onmiddellijk afgebroken.')
        stop['requested'] = True
        log('STOP AANGEVRAAGD: het huidige volledige epoch wordt nog opgeslagen; tweede Ctrl+C breekt direct af.')
    previous_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, on_interrupt)
    try:
        for epoch in range(completed + 1, END_EPOCH + 1):
            rng_start = rng_digest(core, rt.device)
            before = t.layer_snapshot(ctx.model)
            lr = float(ctx.optimizer.param_groups[0]['lr'])
            expected_lr = learning_rate_for_epoch(epoch, c)
            require(abs(lr - expected_lr) <= max(1e-15, abs(expected_lr) * 1e-12),
                    f'Onjuiste learningrate in epoch {epoch}: {lr}, verwacht {expected_lr}.')
            train_rows, train_seconds, train_audit = t.phase(rt, ctx.model, ctx.optimizer, ctx.loaders['train'],
                                                            epoch, 'train', lr, out, log, total_epochs=END_EPOCH)
            train_order = ctx.loaders['train'].validate(out / f'train_order_epoch_{epoch:05d}.npy')
            bn_before_eval = {k: v.clone() for k, v in ctx.model.state_dict().items() if '.bn_dict.' in k}
            test_rows, test_seconds, test_audit = t.phase(rt, ctx.model, ctx.optimizer, ctx.loaders['test'],
                                                         epoch, 'test', lr, out, log, total_epochs=END_EPOCH)
            test_order = ctx.loaders['test'].validate(out / f'test_order_epoch_{epoch:05d}.npy')
            require(ctx.loaders['test'].order == list(range(c['test_examples'])), 'Testvolgorde is gewijzigd.')
            require(all(torch.equal(v, ctx.model.state_dict()[k]) for k, v in bn_before_eval.items()),
                    'Evaluatie heeft BatchNorm-staat gewijzigd.')
            total_steps += len(ctx.loaders['train'])
            bn_audit = t.validate_bn(ctx.model, total_steps)
            adam_audit = t.validate_adam_state(ctx.model, ctx.optimizer, total_steps)
            updates = t.layer_updates(before, t.layer_snapshot(ctx.model), epoch)
            metrics = train_rows + test_rows
            for row in metrics:
                require(row['n'] == c[row['phase'] + '_examples'], 'Een formaat heeft geen volledige dataset gezien.')
            s.write_csv(out / f'metrics_epoch_{epoch:05d}.csv', metrics)
            s.write_csv(out / f'layer_updates_epoch_{epoch:05d}.csv', updates)
            ctx.scheduler.step()
            require(ctx.scheduler.last_epoch == epoch, 'Scheduler-epochteller wijkt af.')
            record = {'epoch': epoch, 'lr_used': lr,
                      'rng_start_sha256': rng_start, 'rng_end_sha256': rng_digest(core, rt.device),
                      'train_seconds': train_seconds,
                      'test_seconds': test_seconds, 'epoch_seconds': train_seconds + test_seconds,
                      'optimizer_steps_total': total_steps, 'train_audit': train_audit, 'test_audit': test_audit,
                      'train_coverage': train_order, 'test_coverage': test_order,
                      'bn_audit': bn_audit, 'adam_audit': adam_audit,
                      'checkpoint_relative': f'checkpoints/epoch_{epoch:05d}.pt'}
            write_json(out / f'epoch_audit_{epoch:05d}.json', record)
            artifacts = [f'train_batches_epoch_{epoch:05d}.jsonl', f'test_batches_epoch_{epoch:05d}.jsonl',
                         f'train_order_epoch_{epoch:05d}.npy', f'test_order_epoch_{epoch:05d}.npy',
                         f'test_predictions_epoch_{epoch:05d}.npz', f'metrics_epoch_{epoch:05d}.csv',
                         f'layer_updates_epoch_{epoch:05d}.csv', f'epoch_audit_{epoch:05d}.json']
            record['artifact_hashes'] = {name: sha256(out / name) for name in artifacts}
            # Publish the epoch in the aggregate history only after its checkpoint
            # is safely written. Raw per-epoch evidence is retained on a save error.
            candidate_trace = copy.deepcopy(trace)
            candidate_trace['metrics'].extend(metrics)
            candidate_trace['layer_updates'].extend(updates)
            candidate_trace['epochs'].append(record)
            payload = core.capture_checkpoint(ctx.model, ctx.optimizer, ctx.scheduler, {}, rt.device,
                                              epoch, total_steps, ctx.contract, candidate_trace, {})
            core.atomic_save(out / record['checkpoint_relative'], payload)
            trace = candidate_trace
            ctx.trace = trace
            completed = epoch
            ctx.report.update(completed_epochs=completed, optimizer_steps=total_steps, svhn_accuracy_measured=True)
            for row in test_rows:
                log(f'Epoch {epoch}/{END_EPOCH} {row["weight_format"]}: {row["correct1"]}/{row["n"]} = {row["top1_percent"]:.6f}%')
            log('CHECKPOINT: ' + str(out / record['checkpoint_relative']))
            if stop['requested'] or epoch >= args.stop_after_epoch: break
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        if trace['metrics']: s.write_csv(out / 'metrics.csv', trace['metrics'])
        if trace['layer_updates']: s.write_csv(out / 'layer_updates.csv', trace['layer_updates'])
        write_json(out / 'training_history.json', trace)
        seconds = [e['epoch_seconds'] for e in trace['epochs']]
        ctx.report['timing'] = {'epoch_seconds': seconds, 'measured_total_epoch_seconds': sum(seconds),
            'measured_100_epoch_seconds': sum(seconds) if completed == END_EPOCH else None,
            'estimated_100_epoch_seconds': (END_EPOCH * sum(seconds) / len(seconds)
                                            if seconds and completed < END_EPOCH else None),
            'basis': 'train+test phases including instrumentation; excludes data preparation, checks, checkpoint writes and exports',
            'estimate_is_not_measured_100_epoch_training': completed < END_EPOCH}
    ctx.report['full_training_completed'] = completed == END_EPOCH
    return completed


def export_results(ctx, out, log):
    torch, a, core = ctx.rt.torch, ctx.a, ctx.rt.core
    ctx.model.eval()
    before = core.cpu_copy(ctx.model.state_dict())
    probe = torch.linspace(-1, 1, 2 * 3 * 40 * 40, device=ctx.rt.device).reshape(2, 3, 40, 40)
    rows, reports = [], {}
    with torch.no_grad():
        for name in a.MODES:
            a.select_mode(ctx.model, name)
            logits = ctx.model(probe)
            payload, diagnostics = a.export_payload(ctx.model, name,
                {'epoch': END_EPOCH, 'config_sha256': core.json_digest(ctx.c),
                 'checkpoint': f'checkpoints/epoch_{END_EPOCH:05d}.pt'})
            path = out / 'exports' / (f'epoch{END_EPOCH:05d}_' + name + '.pt')
            file_info = core.atomic_save(path, payload)
            loaded = torch.load(path, map_location='cpu', weights_only=True)
            rebuilt = a.load_exported_model(ctx.modules.models, loaded, ctx.rt.device)
            for layer in a.TARGET_LAYERS:
                expected = a.quantize_mx(a.effective_reference_weight(ctx.model.get_submodule(layer).weight),
                                         name, ctx.c['arm']).decode()
                require(torch.equal(expected, rebuilt.get_submodule(layer).decoded_weight), 'Exportgewicht wijkt af.')
            reconstructed_logits = rebuilt(probe)
            torch.testing.assert_close(logits, reconstructed_logits, rtol=1e-4, atol=1e-5)
            reports[name] = {**file_info, 'file': str(path.relative_to(out)),
                             'decoded_weights_exact': True, 'synthetic_logits_close': True,
                             'max_abs_logit_difference': float((logits - reconstructed_logits).abs().max()),
                             'full_test_from_export_measured': False}
            rows.extend(diagnostics)
            del rebuilt, loaded, payload
    require(not core.differences(before, core.cpu_copy(ctx.model.state_dict())), 'Export wijzigde modelstaat.')
    ctx.s.write_csv(out / f'quantization_diagnostics_epoch{END_EPOCH:05d}.csv', rows)
    write_json(out / 'export_validation.json', reports)
    ctx.report['exports'] = reports
    log('EXPORT PASS: vijf afzonderlijke compacte modellen; gewichten exact gecontroleerd en synthetische logits vergeleken.')


def verify_unchanged(ctx):
    for name, digest in ctx.source_info['workcopy_files_sha256'].items():
        require(sha256(ctx.source / name) == digest, 'Uitgevoerde bron gewijzigd: ' + name)
    verify_package()
    ctx.report['source_and_package_unchanged'] = True


def feedback_bundle(out):
    files = sorted(p for p in out.rglob('*') if p.is_file() and p.name != 'feedback_bundle.zip'
                   and '__pycache__' not in p.parts and not p.name.endswith('.pending.pt'))
    manifest = {p.relative_to(out).as_posix(): {'sha256': sha256(p), 'bytes': p.stat().st_size} for p in files}
    write_json(out / 'feedback_manifest.json', manifest)
    path = out / 'feedback_bundle.zip'
    with ZipFile(path, 'x', compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for file in files + [out / 'feedback_manifest.json']:
            archive.write(file, file.relative_to(out).as_posix())
    with ZipFile(path) as archive:
        require(archive.testzip() is None, 'Feedback-ZIP is beschadigd.')
    return path


def parse_args(argv=None):
    project = ROOT.parent.parent if ROOT.parent.name == 'software_checks' else Path.cwd()
    parser = argparse.ArgumentParser(description='Afzonderlijke 100-epochtruncatietrainingen A en B; later vergelijken.')
    parser.add_argument('command', choices=['check', 'train', 'compare'])
    parser.add_argument('--arm', choices=['A', 'B'], help='Verplicht bij train; start uitsluitend deze arm.')
    parser.add_argument('--data-root', type=Path, default=project / 'data' / 'svhn')
    parser.add_argument('--output-root', type=Path, default=project / 'mx_runs' / PACKAGE)
    parser.add_argument('--device', choices=['cuda', 'cuda:0', 'cpu'], default='cuda:0')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--resume', type=Path, help='Checkpoint van dezelfde arm en deze 100-epochproef.')
    parser.add_argument('--stop-after-epoch', type=int, default=END_EPOCH)
    parser.add_argument('--run-a', type=Path, help='Voltooide resultaatmap van A, alleen voor compare.')
    parser.add_argument('--run-b', type=Path, help='Voltooide resultaatmap van B, alleen voor compare.')
    parser.add_argument('--local-validation', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.command == 'train' and args.arm is None:
        parser.error('Kies expliciet train --arm A of train --arm B. De andere arm start nooit automatisch.')
    if args.command != 'train' and args.arm is not None:
        parser.error('--arm hoort alleen bij train; check controleert beide armen.')
    if args.command != 'compare' and (args.run_a is not None or args.run_b is not None):
        parser.error('--run-a en --run-b horen alleen bij compare.')
    if args.local_validation and (args.command != 'check' or args.device != 'cpu'):
        parser.error('--local-validation is uitsluitend een interne CPU-check, geen datatraining.')
    if args.command != 'compare' and args.device == 'cpu' and not args.local_validation:
        parser.error('De gebruikersproef vereist CUDA; geen automatische CPU-fallback.')
    if args.command != 'train' and (args.resume or args.download or args.stop_after_epoch != END_EPOCH):
        parser.error('Alleen train gebruikt resume, download of een afwijkend stop-epoch.')
    if not 1 <= args.stop_after_epoch <= END_EPOCH:
        parser.error('Deze training eindigt uiterlijk op epoch100.')
    return args


def resume_command(args, checkpoint):
    """A reviewable PowerShell command; no command is executed automatically."""
    def quote(value):
        return "'" + str(value).replace("'", "''") + "'"
    return ('& ' + quote(sys.executable) + ' ' + quote(ROOT / 'run_train.py')
            + ' train --arm ' + args.arm + ' --resume ' + quote(checkpoint)
            + ' --data-root ' + quote(args.data_root.resolve())
            + ' --output-root ' + quote(args.output_root.resolve())
            + ' --device ' + args.device)


def main(argv=None):
    args = parse_args(argv)
    if args.command == 'check' and args.device.startswith('cuda'):
        # Check-time only. A later training process retains the original policy.
        if os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in (':4096:8', ':16:8'):
            os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    suffix = args.command + ('_' + args.arm if args.command == 'train' else '')
    out = (args.output_root / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + suffix)).resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = {'schema': 'mx-five-truncation-train100-report-v1', 'status': 'RUNNING',
              'command': args.command, 'package': PACKAGE,
              'started_at': datetime.now().astimezone().isoformat(),
              'output_directory': str(out), 'completed_epochs': 0,
              'full_training_completed': False, 'warnings': [],
              'limitations': ['One seed per arm; no estimate of across-seed training variability.',
                              'FP32 numerical MX weight emulator with A32; no native hardware timing or energy measurement.',
                              'Fixed seed and restored RNG do not guarantee bit-identical CUDA runs or resumes.',
                              'Equal five loss coefficients do not imply equal gradient norms.']}
    if args.command == 'train':
        report['arm'] = args.arm
    log, started, exit_code = Log(out / 'run.log'), time.perf_counter(), 1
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
            if args.command == 'compare':
                manifest, reuse = verify_package()
                report.update(package_sha256=manifest, source_reuse=reuse, interpreter=sys.executable)
                import pair_support
                pair_support.compare_runs(args, out, report, log)
                verify_package()
            else:
                if args.command == 'train':
                    log('TRAINING ' + args.arm + ': alleen deze arm, tot epoch100. De andere arm start niet automatisch.')
                    log('STARTBELEID: ' + ('expliciet checkpoint hervatten' if args.resume else 'volledig vanaf nul'))
                ctx = create_context(args, out, report, log)
                if args.command == 'check':
                    run_check(ctx, out, log)
                    report['checked_arms'] = ['A', 'B']
                else:
                    prepare_training(ctx, args, out, log)
                    completed = run_epochs(ctx, args, out, log)
                    if completed == END_EPOCH:
                        export_results(ctx, out, log)
                    else:
                        report['status'], exit_code = 'STOPPED_AT_EPOCH_BOUNDARY', 2
                        log('TRAINING GEPAUZEERD: voltooid epoch veilig opgeslagen; de honderd-epochproef is nog niet volledig.')
                    verify_unchanged(ctx)
            if report['status'] == 'RUNNING':
                report['status'], exit_code = 'PASS', 0
            elif report['status'] == 'PASS':
                exit_code = 0
    except BaseException as exc:
        report['status'] = 'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAIL'
        report['error'], report['traceback'] = repr(exc), traceback.format_exc()
        exit_code = 130 if isinstance(exc, KeyboardInterrupt) else 1
        log(report['status'] + ': ' + str(exc))
        log(report['traceback'])
    finally:
        report['warnings'] = list(grouped_warnings.values())
        report['ended_at'] = datetime.now().astimezone().isoformat()
        report['session_wall_seconds'] = time.perf_counter() - started
        if args.command == 'train' and report['status'] != 'PASS' and 1 <= report['completed_epochs'] < END_EPOCH:
            checkpoint = out / 'checkpoints' / f"epoch_{report['completed_epochs']:05d}.pt"
            if checkpoint.is_file() and checkpoint.with_suffix('.pt.sha256').is_file():
                report['resume_command_powershell'] = resume_command(args, checkpoint)
                log('HERVATTEN VANAF HET LAATSTE VEILIGE CHECKPOINT:')
                log(report['resume_command_powershell'])
        try:
            from notebook_support import write_notebook
            write_notebook(out)
            shutil.copy2(ROOT / 'README.md', out / 'README_experiment.md')
            shutil.copy2(ROOT / 'PROTOCOL.md', out / 'PROTOCOL_experiment.md')
        except BaseException as exc:
            report['reporting_error'] = repr(exc)
            report['status'], exit_code = 'FAIL', 1
            log('RAPPORTAGE FAIL: ' + str(exc))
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


