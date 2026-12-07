from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from r2ctrl.paper_acceptance.verifier_subset import run_multi_verifier_subset


def main() -> None:
    report = run_multi_verifier_subset()
    print(json.dumps(report["counts"], ensure_ascii=True, sort_keys=True))
    for method, values in report["summary"].items():
        print(
            f"{method}: top1={values['top1_optimal']['mean']:.3f} "
            f"regret={values['utility_regret']['mean']:.3f} "
            f"UIF={values['uif']['mean']:.3f} success={values['task_success']['mean']:.3f}"
        )
    print(f"passed={report['passed']}")


if __name__ == "__main__":
    main()
