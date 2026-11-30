"""Reproduce numerical model checks on the real source, without SVHN data.

Run with the package's dependencies available. Results go to a fresh temporary
directory. This developer test does not claim a new dataset accuracy.
"""
from pathlib import Path
import json
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import svhn_support as support
import probe_support as probe


def main():
    out = Path(tempfile.mkdtemp(prefix='mx_five_truncation_models_'))
    source, source_info = support.legacy.prepare_source(out)
    runtime = support.runtime(20261115, 'cpu', strict=False)
    runtime.torch.set_num_threads(2)
    modules = support.import_source(source)
    ctx = probe.prepare_models(modules, runtime.device, out, print)
    checks = probe.check_models(ctx, runtime.device, print)
    integrity = probe.verify_source_unchanged(ctx)
    assert len(ctx.numeric_diagnostics_rows) == 78
    assert len(ctx.storage_rows) == 13
    assert len(ctx.models) == 13
    assert ctx.path_equivalence['status'] == 'PASS'
    assert all(value == 0.0 for value in checks['direct_logits_vs_original_max_abs_difference'].values())
    assert checks['E4_chain_max_abs_logit_difference'] == 0.0
    report = {'status': 'PASS', 'scope': 'Real epoch100 source; synthetic CPU model validation; no new SVHN accuracy',
              'source': ctx.source_integrity, 'models': checks, 'immutability': integrity,
              'weight_diagnostic_rows': len(ctx.numeric_diagnostics_rows),
              'storage_rows': len(ctx.storage_rows), 'conversion_rows': len(ctx.conversion_rows),
              'path_equivalence': ctx.path_equivalence}
    (out / 'model_validation_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('Validatieresultaat:', out)
    return report


if __name__ == '__main__':
    main()
