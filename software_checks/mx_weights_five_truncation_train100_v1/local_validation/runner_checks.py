"""Actual CNN-8, tiny synthetic CPU data, 100 epochs and guarded resume.

This developer fixture is separate from the public CUDA/SVHN command. All
outputs go to a new directory outside the package and are not research scores.
"""
from __future__ import annotations

import argparse
import ast
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def fixture(out, arm):
    import torch
    import svhn_support as s
    import truncation_adapter as a
    import joint_support as t
    import run_train as runner
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    rt = s.runtime(20261009, 'cpu', strict=False)
    source, source_info = s.legacy.prepare_source(out)
    for name in list(sys.modules):
        if name.split('.')[0] in ('models', 'datasets', 'optimizer', 'utils'):
            del sys.modules[name]
    modules = s.import_source(source)
    c = runner.config(arm)
    c.update(train_examples=2, test_examples=2, batch_size=2, pin_memory=False)
    generator = torch.Generator().manual_seed(1701)
    loaders, dataset_files = {}, {}
    for phase in ('train', 'test'):
        x = torch.randn(2, 3, 40, 40, generator=generator)
        y = torch.arange(2)
        data = torch.utils.data.TensorDataset(x, y)
        loaders[phase] = s.TrackedLoader(torch.utils.data.DataLoader(s.IndexedDataset(data),
            batch_size=2, shuffle=phase == 'train', num_workers=0, pin_memory=False))
        dataset_files[phase] = {'sha256': hashlib.sha256(x.numpy().tobytes() + y.numpy().tobytes()).hexdigest(),
                                'examples': 2, 'synthetic_fixture_only': True}
    model = t.build_model(modules, 'joint', rt.device, arm=arm)
    optimizer = modules.optimizer.get_optimizer_config(model, 'adam', c['lr'], c['weight_decay'])
    scheduler = modules.optimizer.get_lr_scheduler('adam', optimizer, c['scheduler_milestones'])
    selection = {'synthetic_fixture_only': True, 'train': 2, 'test': 2}
    transforms = {'train': 'synthetic tensor', 'test': 'synthetic tensor'}
    manifest = {name: runner.sha256(ROOT / name) for name in
                ('run_train.py', 'joint_support.py', 'truncation_adapter.py', 'truncation_core.py')}
    report = {'schema': 'mx-five-truncation-train100-report-v1', 'package': runner.PACKAGE,
              'command': 'train', 'config': c, 'arm': arm, 'status': 'DEVELOPMENT_FIXTURE',
              'synthetic_fixture_only': True, 'completed_epochs': 0, 'full_training_completed': False,
              'environment': rt.environment, 'execution_settings': rt.settings, 'source': source_info,
              'dataset_selection': selection, 'dataset_files': {'files': dataset_files},
              'transforms': transforms, 'package_sha256': manifest, 'warnings': []}
    contract = {'config': c, 'synthetic_fixture_only': True, 'environment': rt.environment,
                'settings': rt.settings, 'source_files': source_info['workcopy_files_sha256'],
                'package_sha256': manifest, 'data_files': dataset_files,
                'dataset_selection': selection, 'transforms': transforms}
    return SimpleNamespace(rt=rt, s=s, a=a, t=t, c=c, model=model, optimizer=optimizer,
        scheduler=scheduler, loaders=loaders, contract=contract, report=report,
        source=source, source_info=source_info, modules=modules, manifest=manifest)


def log(message):
    if message.startswith('CHECKPOINT') and any(f'epoch_{e:05d}' in message for e in (1, 49, 50, 51, 75, 76, 90, 91, 99, 100)):
        print(message, flush=True)


def run_full(out, arm):
    import run_train as runner
    ctx = fixture(out, arm)
    assert runner.run_epochs(ctx, SimpleNamespace(resume=None, stop_after_epoch=100), out, log) == 100
    state = ctx.rt.core.load_verified(out / 'checkpoints/epoch_00100.pt')
    assert state['completed_epoch'] == 100 and state['next_epoch'] == 101
    assert state['optimizer_steps'] == 100 and len(state['trace']['metrics']) == 1000
    assert ctx.report['full_training_completed'] is True
    assert ctx.report['timing']['estimated_100_epoch_seconds'] is None
    for row in state['trace']['epochs']:
        epoch = row['epoch']
        expected = 0.001 if epoch <= 50 else (0.0001 if epoch <= 75 else (0.00001 if epoch <= 90 else 0.000001))
        assert abs(row['lr_used'] - expected) < 1e-15
        assert row['optimizer_steps_total'] == epoch
    runner.export_results(ctx, out, log)
    assert len(ctx.report['exports']) == 5
    for item in ctx.report['exports'].values():
        assert item['file'].startswith('exports/epoch00100_') and (out / item['file']).is_file()
        assert item['decoded_weights_exact']
    ctx.report['status'] = 'PASS'
    runner.write_json(out / 'report.json', ctx.report)
    print('FULL ' + arm + ': PASS', flush=True)


def reject_resume(out, arm, checkpoint, expected_message):
    import run_train as runner
    ctx = fixture(out, arm)
    try:
        runner.run_epochs(ctx, SimpleNamespace(resume=checkpoint, stop_after_epoch=100), out, log)
    except RuntimeError as exc:
        assert expected_message in str(exc), str(exc)
    else:
        raise AssertionError('An invalid resume checkpoint was accepted')


def finish_checks(root):
    import torch
    import run_train as runner
    import resume_core as core
    report = {'status': 'RUNNING', 'scope': 'actual CNN-8, two synthetic examples per split, CPU; no SVHN accuracy',
              'fixture_root': str(root), 'checks': {}}
    assert runner.END_EPOCH == 100
    assert runner.parse_args(['train', '--arm', 'A']).resume is None
    assert runner.parse_args(['train', '--arm', 'B']).stop_after_epoch == 100
    assert runner.parse_args(['compare']).arm is None
    for arguments in (['train'], ['train', '--arm', 'both'], ['train', '--arm', 'A', '--device', 'cpu', '--local-validation']):
        try:
            runner.parse_args(arguments)
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError('Invalid CLI selection accepted')
    report['checks']['explicit_single_arm_no_both_or_CPU_training'] = True

    states = {arm: core.load_verified(root / 'arms' / arm / 'checkpoints/epoch_00100.pt') for arm in ('A', 'B')}
    ha, hb = states['A']['trace'], states['B']['trace']
    assert ha['initialization_state_sha256'] == hb['initialization_state_sha256']
    assert ha['initial_rng_sha256'] == hb['initial_rng_sha256']
    for ea, eb in zip(ha['epochs'], hb['epochs']):
        for name in ('rng_start_sha256', 'rng_end_sha256'):
            assert ea[name] == eb[name]
        for phase in ('train', 'test'):
            assert ea[phase + '_coverage']['order_sha256'] == eb[phase + '_coverage']['order_sha256']
    assert core.differences(states['A']['model'], states['B']['model'])
    report['checks']['two_fresh_interpreters_actual_100_epochs_and_all_LR_boundaries'] = True
    report['checks']['both_initial_states_and_all_100_RNG_and_order_pairs_match'] = True
    report['checks']['ten_epoch100_exports_and_actual_A_B_weight_difference'] = True

    for arm, start, stop in [('A', 49, 51), ('B', 99, 100)]:
        out = root / f'resumed_{arm}_{start}_to_{stop}'
        ctx = fixture(out, arm)
        source = root / 'arms' / arm / f'checkpoints/epoch_{start:05d}.pt'
        assert runner.run_epochs(ctx, SimpleNamespace(resume=source, stop_after_epoch=stop), out, log) == stop
        actual = core.load_verified(out / f'checkpoints/epoch_{stop:05d}.pt')
        expected = core.load_verified(root / 'arms' / arm / f'checkpoints/epoch_{stop:05d}.pt')
        for key in ('model', 'optimizer', 'scheduler', 'rng'):
            assert not core.differences(expected[key], actual[key]), (arm, start, key)
        assert not core.differences(expected['trace']['metrics'], actual['trace']['metrics'])
        assert ctx.report['initial_rng_sha256'] == expected['trace']['initial_rng_sha256']
        assert ctx.report['full_training_completed'] is (stop == 100)
        assert (out / 'test_predictions_epoch_00001.npz').is_file()
        report['checks'][f'resume_{arm}_{start}_to_{stop}_exact_CPU_with_all_earlier_evidence'] = True

    reject_resume(root / 'reject_cross_arm', 'A', root / 'arms/B/checkpoints/epoch_00099.pt', 'dezelfde arm')
    reject_resume(root / 'reject_completed', 'A', root / 'arms/A/checkpoints/epoch_00100.pt', 'trainings-epoch1..99')
    pilot = copy.deepcopy(core.load_verified(root / 'arms/A/checkpoints/epoch_00005.pt'))
    pilot['contract']['config']['schema'] = 'mx-five-truncation-pilot5-protocol-v1'
    invalid = root / 'invalid_pilot' / 'epoch_00005.pt'
    core.atomic_save(invalid, pilot)
    reject_resume(root / 'reject_pilot', 'A', invalid, 'geen pilotcheckpoint')
    report['checks']['cross_arm_completed_and_pilot_resume_rejected'] = True

    out = root / 'save_failure_100'
    ctx = fixture(out, 'A')
    original_save = core.atomic_save
    def fail_last(path, payload):
        if path.name == 'epoch_00100.pt':
            raise OSError('SIMULATED_CHECKPOINT_WRITE_FAILURE')
        return original_save(path, payload)
    core.atomic_save = fail_last
    try:
        try:
            runner.run_epochs(ctx, SimpleNamespace(resume=root / 'arms/A/checkpoints/epoch_00099.pt',
                                                   stop_after_epoch=100), out, log)
        except OSError as exc:
            assert 'SIMULATED_CHECKPOINT' in str(exc)
        else:
            raise AssertionError('Checkpoint failure swallowed')
    finally:
        core.atomic_save = original_save
    assert ctx.report['completed_epochs'] == 99
    history = json.loads((out / 'training_history.json').read_text())
    assert len(history['epochs']) == 99 and len(history['metrics']) == 990
    assert (out / 'metrics_epoch_00100.csv').is_file()
    assert not (out / 'checkpoints/epoch_00100.pt').exists()
    report['checks']['save_failure_keeps_raw_epoch100_without_false_completion'] = True
    report['status'] = 'PASS'
    runner.write_json(root / 'runner_validation_report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--child-arm', choices=['A', 'B'])
    parser.add_argument('--output-root', type=Path)
    args = parser.parse_args()
    if args.child_arm:
        run_full(args.output_root, args.child_arm)
        return
    root = args.output_root or Path(tempfile.mkdtemp(prefix='mx_truncation_train100_runner_'))
    root.mkdir(parents=True, exist_ok=True)
    processes = []
    for arm in ('A', 'B'):
        command = [sys.executable, '-B', str(Path(__file__).resolve()), '--child-arm', arm,
                   '--output-root', str(root / 'arms' / arm)]
        processes.append(subprocess.Popen(command, env={**os.environ, 'PYTHONIOENCODING': 'utf-8'}))
    for process in processes:
        assert process.wait() == 0, 'Synthetic full-arm subprocess failed'
    report = finish_checks(root)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
