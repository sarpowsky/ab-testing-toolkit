#!/usr/bin/env python
"""Run the Monte Carlo validation harness and write results JSON + figures.

Usage::

    python scripts/run_validation.py                 # full pre-registered run
    python scripts/run_validation.py --fast          # reduced-rep CI smoke run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from validation.monte_carlo import run_validation  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "mc.yaml"))
    parser.add_argument("--out", default=str(ROOT / "results" / "mc_validation.json"))
    parser.add_argument("--figures", default=str(ROOT / "figures"))
    parser.add_argument("--fast", action="store_true", help="reduced reps for CI smoke")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    results = run_validation(
        config_path=args.config,
        fast=args.fast,
        seed=args.seed,
        out_path=args.out,
        figures_dir=None if args.no_figures else args.figures,
        make_figures=not args.no_figures,
    )
    gs = results["power_grid_summary"]
    seq = results["sequential_peeking"]
    print(f"mode: {results['config']['mode']}  runtime: {results['run']['runtime_seconds']:.1f}s")
    print(
        f"power grid: {gs['n_pass']}/{gs['n_cells']} cells pass "
        f"(max |type1-alpha|={gs['max_abs_type1_deviation']:.4f}, "
        f"max |power-target|={gs['max_abs_power_deviation']:.4f}, "
        f"max |cov-(1-alpha)|={gs['max_abs_coverage_deviation']:.4f})"
    )
    print(
        f"peeking K={seq['looks']}: always-peek FP={seq['always_peek_fp']:.3%} "
        f"(±{seq['always_peek_fp_se']:.3%}), OBF FWER={seq['obf_fwer']:.3%}, "
        f"fixed power={seq['fixed_power_nominal']:.0%}, "
        f"sequential power={seq['sequential_power']:.3%}, "
        f"power cost={seq['power_cost_pp']:.2f} pp"
    )
    print(f"pass flags: {results['pass_flags']}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
