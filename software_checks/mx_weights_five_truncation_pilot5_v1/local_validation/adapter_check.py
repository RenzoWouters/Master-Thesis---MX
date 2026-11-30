"""Internal CPU execution of actual adapter checks; no SVHN examples."""
from pathlib import Path
import json
import tempfile
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import svhn_support as s
import test_truncation_joint


def main():
    report = {}
    with tempfile.TemporaryDirectory(prefix='truncation_qat_adapter_') as tmp:
        out = Path(tmp)
        source, info = s.legacy.prepare_source(out)
        rt = s.runtime(20261009, 'cpu', strict=False)
        rt.torch.set_num_threads(2)
        modules = s.import_source(source)
        try:
            test_truncation_joint.run_tests(modules, rt, source, print, checks=report)
        finally:
            (ROOT / 'local_validation' / 'adapter_cpu_report.json').write_text(
                json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    print('ADAPTER CPU CHECK: PASS')


if __name__ == '__main__':
    main()
