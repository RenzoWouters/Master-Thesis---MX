"""Developer-only CPU fixtures: two real fresh interpreters, real CNN-8.

These checks do not open SVHN and do not measure research accuracy. The public
runner does not expose this fixture or any CPU data-training fallback.
"""
from __future__ import annotations

import csv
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
    import train_arm as worker
    out.mkdir(parents=True)
    torch.set_num_threads(2)
    rt = s.runtime(20261009, 'cpu', strict=False)
    source, source_info = s.legacy.prepare_source(out)
    modules = s.import_source(source)
    c = worker.config(arm)
    c.update(train_examples=4, test_examples=3, batch_size=2, pin_memory=False)
    generator = torch.Generator().manual_seed(1701)
    loaders = {}
    for phase, size in [('train', 4), ('test', 3)]:
        data = torch.utils.data.TensorDataset(torch.randn(size, 3, 40, 40, generator=generator),
                                              torch.arange(size) % 10)
        loaders[phase] = s.TrackedLoader(torch.utils.data.DataLoader(s.IndexedDataset(data),
            batch_size=2, shuffle=phase == 'train', num_workers=0, pin_memory=False))
    model = t.build_model(modules, 'joint', rt.device, arm=arm)
    optimizer = modules.optimizer.get_optimizer_config(model, 'adam', c['lr'], c['weight_decay'])
    scheduler = modules.optimizer.get_lr_scheduler('adam', optimizer, c['scheduler_milestones'])
    report = {'config': c, 'arm': arm, 'status': 'DEVELOPMENT_FIXTURE',
              'synthetic_fixture_only': True, 'completed_epochs': 0,
              'environment': rt.environment, 'execution_settings': rt.settings, 'source': source_info,
              'dataset_selection': {'synthetic_fixture': True, 'train': 4, 'test': 3},
              'dataset_files': {'files': {'fixture': {'sha256': 'local-generator-seed1701'}}},
              'transforms': {'train': 'synthetic tensor', 'test': 'synthetic tensor'}}
    contract = {'config': c, 'synthetic_fixture_only': True,
                'source_sha256': source_info['workcopy_files_sha256']}
    return SimpleNamespace(rt=rt, s=s, a=a, t=t, c=c, model=model, optimizer=optimizer,
        scheduler=scheduler, loaders=loaders, contract=contract, report=report,
        source=source, source_info=source_info, modules=modules)


def execute_fixture(out, arm, fail_save=False):
    import train_arm as worker
    ctx = fixture(out, arm)
    original_save = ctx.rt.core.atomic_save
    if fail_save:
        def fail_epoch5(path, payload):
            if path.name == 'epoch_00005.pt':
                raise OSError('SIMULATED_CHECKPOINT_WRITE_FAILURE')
            return original_save(path, payload)
        ctx.rt.core.atomic_save = fail_epoch5
    try:
        try:
            completed = worker.run_epochs(ctx, SimpleNamespace(resume=None, stop_after_epoch=5), out,
                                         lambda message: None)
        except OSError as exc:
            assert fail_save and 'SIMULATED_CHECKPOINT' in str(exc)
            assert ctx.report['completed_epochs'] == 4
            with (out / 'metrics.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            assert len(rows) == 40 and max(int(r['epoch']) for r in rows) == 4
            assert (out / 'metrics_epoch_00005.csv').is_file()
            assert not (out / 'checkpoints/epoch_00005.pt').exists()
            return {'save_failure_keeps_raw_evidence_without_false_completed_epoch': True}
        assert not fail_save, 'Simulated save failure was swallowed.'
        assert completed == 5
        checkpoint = ctx.rt.core.load_verified(out / 'checkpoints/epoch_00005.pt')
        assert checkpoint['optimizer_steps'] == 10
        assert len(checkpoint['trace']['metrics']) == 50
        assert checkpoint['contract']['config']['arm'] == arm
        worker.export_results(ctx, out, lambda message: None)
        assert len(ctx.report['exports']) == 5
        ctx.report['status'] = 'PASS'
        worker.write_json(out / 'report.json', ctx.report)
        return {'five_epochs_and_exports': True}
    finally:
        ctx.rt.core.atomic_save = original_save


def run_checks(output_root=None):
    import pair_support
    import train_arm as worker
    root = Path(output_root) if output_root else Path(tempfile.mkdtemp(prefix='mx_truncation_pair_'))
    root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    for arm in ('A', 'B'):
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--fixture', arm,
                                 str(root / 'arms' / arm)], capture_output=True, text=True, env=env)
        assert result.returncode == 0, result.stdout + result.stderr
        print('Synthetische afzonderlijke interpreter arm ' + arm + ': PASS', flush=True)
    pair = pair_support.audit_pair(root, ROOT / 'reference_direct5')
    assert pair['status'] == 'PASS', pair
    assert all(pair['checks'].values())
    worker.write_json(root / 'paired_report.json', pair)
    # The intentional difference must actually reach trained shared weights.
    import torch
    ca = torch.load(root / 'arms/A/checkpoints/epoch_00005.pt', map_location='cpu', weights_only=True)
    cb = torch.load(root / 'arms/B/checkpoints/epoch_00005.pt', map_location='cpu', weights_only=True)
    assert any(not torch.equal(ca['model'][key], cb['model'][key])
               for key in ca['model'] if key.endswith('.weight'))
    failure = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--save-failure',
                              str(root / 'save_failure')], capture_output=True, text=True, env=env)
    assert failure.returncode == 0, failure.stdout + failure.stderr
    # Manipulate a copy of a report, leaving all raw fixture outputs untouched,
    # to confirm comparison cannot silently normalize away a teacher change.
    import copy
    a = copy.deepcopy(ca['contract']['config'])
    b = copy.deepcopy(cb['contract']['config'])
    assert pair_support.normalized_config(a) == pair_support.normalized_config(b)
    b['teacher_formats']['E3M2'] = ['E4M3']
    assert pair_support.normalized_config(a) != pair_support.normalized_config(b)
    report = {'status': 'PASS', 'scope': 'synthetic CPU; no SVHN accuracy',
              'both_fresh_interpreters_five_epochs': True,
              'pair_initial_state_rng_orders_protocol': pair['checks'],
              'actual_A_B_trained_weights_differ': True,
              'ten_route_exports_exact_decoded_weights': True,
              'save_failure_preserves_raw_epoch5_without_false_completion': True,
              'teacher_protocol_difference_not_ignored': True}
    worker.write_json(root / 'validation_report.json', report)
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--fixture':
        execute_fixture(Path(sys.argv[3]), sys.argv[2])
    elif len(sys.argv) > 1 and sys.argv[1] == '--save-failure':
        execute_fixture(Path(sys.argv[2]), 'A', fail_save=True)
    else:
        run_checks(sys.argv[1] if len(sys.argv) > 1 else None)
