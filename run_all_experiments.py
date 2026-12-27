"""Single-command reproducibility runner for SimRSI v0.3.0 Stage A, Stage B, and Stage C benchmarks."""

from __future__ import annotations

import argparse
import os
import unittest

from dynamimic_rsi.experiments.stage_a_audit import run_stage_a
from dynamimic_rsi.experiments.stage_b_benchmark import run_stage_b
from dynamimic_rsi.experiments.stage_c_skill_reuse import run_stage_c


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SimRSI v0.3.0 verification tests and Stage A/B/C experiments.")
    parser.add_argument("--out-dir", type=str, default=os.path.join(os.path.dirname(__file__), "results"))
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--stages", type=str, default="A,B,C", help="Comma-separated stages to run: A,B,C")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if not args.skip_tests:
        print("=== [0/3] Running 10-Gate Unit & Counterexample Test Suite ===")
        suite = unittest.defaultTestLoader.discover("dynamimic_rsi/tests", pattern="test_*.py")
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        if not res.wasSuccessful():
            raise SystemExit(1)

    stages = {s.strip().upper() for s in args.stages.split(",") if s.strip()}
    if "A" in stages:
        run_stage_a(os.path.join(args.out_dir, "stage_a_contact_audit.json"))
    if "B" in stages:
        run_stage_b(os.path.join(args.out_dir, "stage_b_ablation.json"))
    if "C" in stages:
        run_stage_c(os.path.join(args.out_dir, "stage_c_skill_reuse.json"))


if __name__ == "__main__":
    main()
