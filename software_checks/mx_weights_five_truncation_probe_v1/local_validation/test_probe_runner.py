"""Synthetic verification of the post-hoc evaluation and failure boundaries.

No SVHN image or training step is used. The new research data remain untouched.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))

import numpy as np
import torch
from torch import nn

import run_probe as runner
from truncation_core import VARIANTS

torch.set_num_threads(2)


class FixedModel(nn.Module):
    def __init__(self, behavior='normal'):
        super().__init__()
        self.register_buffer('bias', torch.zeros(10))
        self.behavior = behavior
        self.calls = 0

    def forward(self, images):
        self.calls += 1
        value = images.reshape(images.shape[0], -1)[:, :10] + self.bias
        if self.behavior == 'nan_second_batch' and self.calls > 1:
            return value * float('nan')
        if self.behavior == 'different_chain':
            return value.roll(1, dims=1)
        if self.behavior == 'change_buffer':
            self.bias.add_(1)
        return value


def fixture(root, name, *, behavior=None, historical_mismatch=False):
    out = root / name
    out.mkdir()
    images = torch.zeros((5, 3, 40, 40))
    for index in range(5):
        images[index].view(-1)[index] = 5
    labels = torch.tensor([0, 1, 2, 3, 9], dtype=torch.int64)
    indices = torch.arange(5)
    batches = [(images[:3], labels[:3], indices[:3]), (images[3:], labels[3:], indices[3:])]
    variants = copy.deepcopy(VARIANTS)
    models = {item['variant']: FixedModel((behavior or {}).get(item['variant'], 'normal')).eval().requires_grad_(False)
              for item in variants}
    reference = {fmt: np.arange(5, dtype=np.int16) for fmt in runner.DIRECT_FORMATS}
    reference['labels'] = labels.numpy().astype(np.int16)
    reference['sample_indices'] = indices.numpy().astype(np.int32)
    if historical_mismatch:
        reference['E4M3'][0] = 9
    ctx = SimpleNamespace(models=models, variants=variants, reference_predictions=reference,
                          reference_metrics={fmt: {'correct1': 4, 'n': 5} for fmt in runner.DIRECT_FORMATS})
    return out, ctx, batches, {}


def must_fail(call, message):
    try:
        call()
    except RuntimeError as exc:
        assert message in str(exc), (message, str(exc))
        return str(exc)
    raise AssertionError('Expected failure did not occur: ' + message)


def main():
    root = Path(tempfile.mkdtemp(prefix='mx_five_probe_runner_'))
    checks = []
    out, ctx, batches, report = fixture(root, 'complete')
    before = runner.frozen_state(ctx.models)
    rows = runner.run_evaluation(ctx, batches, 'cpu', out, report, lambda _: None,
                                 expected_n=5, synthetic_only=True)
    assert len(rows) == 13 and all(row['n'] == 5 and row['correct1'] == 4 for row in rows)
    assert report['evaluation_complete'] and not report['svhn_accuracy_measured']
    assert report['direct_reference_check']['status'] == 'PASS'
    assert report['chain_equality_check']['status'] == 'PASS'
    assert report['frozen_model_check']['status'] == 'PASS'
    assert all(model.calls == 2 for model in ctx.models.values()), 'Every route must have independent forwards.'
    assert runner.frozen_state(ctx.models) == before
    with np.load(out / 'predictions.npz', allow_pickle=False) as values:
        assert np.array_equal(values['sample_indices'], np.arange(5))
        assert all(values['logits_' + item['variant']].shape == (5, 10) for item in VARIANTS)
        assert all(values['top5_' + item['variant']].shape == (5, 5) for item in VARIANTS)
    checks.append({'case': 'thirteen_independent_variants_complete_metrics_and_predictions', 'status': 'PASS'})

    out, ctx, batches, report = fixture(root, 'historical_mismatch', historical_mismatch=True)
    must_fail(lambda: runner.run_evaluation(ctx, batches, 'cpu', out, report, lambda _: None,
                                           expected_n=5, synthetic_only=True),
              'Een directe controle reproduceert')
    assert report['completed_examples'] == 5 and not report['evaluation_complete']
    assert report['direct_reference_check']['status'] == 'FAIL'
    assert report['direct_reference_check']['formats']['E4M3']['prediction_mismatches'] == 1
    assert (out / 'metrics.csv').is_file() and (out / 'predictions.npz').is_file()
    assert not (out / 'partial_metrics.csv').exists()
    checks.append({'case': 'historical_mismatch_fails_and_preserves_complete_measurements', 'status': 'PASS'})

    out, ctx, batches, report = fixture(root, 'nan', behavior={'direct_E3M2': 'nan_second_batch'})
    must_fail(lambda: runner.run_evaluation(ctx, batches, 'cpu', out, report, lambda _: None,
                                           expected_n=5, synthetic_only=True), 'Niet-eindige logits')
    assert report['completed_examples'] == 3 and not report['evaluation_complete']
    assert (out / 'partial_metrics.csv').is_file() and not (out / 'metrics.csv').exists()
    with np.load(out / 'predictions_partial.npz', allow_pickle=False) as values:
        assert all(values['pred_' + item['variant']].shape == (3,) for item in VARIANTS)
    failed = json.loads((out / 'failed_batch.json').read_text())
    assert failed['batch'] == 2 and failed['active_variant'] == 'direct_E3M2'
    checks.append({'case': 'nan_preserves_only_complete_batches_and_failure_location', 'status': 'PASS'})

    out, ctx, batches, report = fixture(root, 'different_chain',
                                       behavior={runner.EQUAL_CHAINS[1]: 'different_chain'})
    must_fail(lambda: runner.run_evaluation(ctx, batches, 'cpu', out, report, lambda _: None,
                                           expected_n=5, synthetic_only=True), 'twee E4M3-ketens')
    assert report['completed_examples'] == 0 and report['chain_equality_check']['status'] == 'FAIL'
    assert (out / 'predictions_partial.npz').is_file()
    checks.append({'case': 'unequal_e4_chains_rejected_before_batch_commit', 'status': 'PASS'})

    out, ctx, batches, report = fixture(root, 'changed_buffer', behavior={'direct_E5M2': 'change_buffer'})
    must_fail(lambda: runner.run_evaluation(ctx, batches, 'cpu', out, report, lambda _: None,
                                           expected_n=5, synthetic_only=True), 'bevroren modelparameter of buffer')
    assert report['frozen_model_check']['status'] == 'FAIL'
    assert not report['evaluation_complete'] and not (out / 'metrics.csv').exists()
    checks.append({'case': 'changed_frozen_buffer_rejected', 'status': 'PASS'})

    out, ctx, batches, report = fixture(root, 'incomplete')
    must_fail(lambda: runner.run_evaluation(ctx, batches[:1], 'cpu', out, report, lambda _: None,
                                           expected_n=5, synthetic_only=True), 'Onvolledige testset')
    assert report['completed_examples'] == 3 and not report['evaluation_complete']
    assert not (out / 'metrics.csv').exists()
    checks.append({'case': 'incomplete_loader_not_reported_as_complete', 'status': 'PASS'})

    out, ctx, batches, report = fixture(root, 'wrong_indices')
    images, labels, indices = batches[0]
    batches[0] = (images, labels, indices.flip(0))
    must_fail(lambda: runner.run_evaluation(ctx, batches, 'cpu', out, report, lambda _: None,
                                           expected_n=5, synthetic_only=True), 'oorspronkelijke volledige volgorde')
    assert report['completed_examples'] == 0 and not report['evaluation_complete']
    checks.append({'case': 'changed_sample_order_rejected', 'status': 'PASS'})

    for arguments in (['train'], ['evaluate', '--device', 'cpu'],
                      ['evaluate', '--device', 'cpu', '--local-validation'], ['check', '--unknown']):
        result = subprocess.run([sys.executable, str(PACKAGE / 'run_probe.py'), *arguments],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding='utf-8', errors='replace')
        assert result.returncode == 2, (arguments, result.stdout)
        assert result.stdout.rstrip().splitlines()[-1] == 'GLOBAAL RESULTAAT: FAIL', result.stdout
    checks.append({'case': 'four_invalid_cli_requests_end_with_global_fail', 'status': 'PASS'})
    result = {'status': 'PASS', 'scope': 'Five synthetic images on CPU; no SVHN results or training.',
              'python': sys.version.split()[0], 'torch': str(torch.__version__), 'checks': checks,
              'full_svhn_evaluation_executed': False, 'cuda_evaluation_executed': False}
    (PACKAGE / 'local_validation' / 'runner_validation_report.json').write_text(
        json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
    print('Synthetic fixture directory:', root)
    return result


if __name__ == '__main__':
    main()
