#!/usr/bin/env python
"""Run the Cookie Cats analysis pipeline -> results JSON, figures, stakeholder report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cases.cookie_cats import analyze, data, report  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "cookie_cats.yaml"))
    parser.add_argument("--data", default=None, help="path to cookie_cats.csv")
    parser.add_argument("--out", default=str(ROOT / "results" / "cookie_cats.json"))
    parser.add_argument("--report", default=str(ROOT / "reports" / "cookie_cats_report.md"))
    parser.add_argument("--figures", default=str(ROOT / "figures"))
    parser.add_argument("--no-report", action="store_true", help="only write results JSON")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    cfg = data.load_case_config(args.config)
    data_path = Path(args.data) if args.data else ROOT / cfg["dataset"]["raw_path"]
    if not data_path.exists():
        print(f"data file not found at {data_path}; downloading...")
        data.download_cookie_cats(config_path=args.config, dest=data_path)

    results = analyze.run_analysis(
        config_path=args.config, data_path=data_path, out_path=args.out
    )
    print(f"rows: {results['dataset']['rows']}  groups: {results['dataset']['groups']}")
    s = results["srm"]
    print(
        f"SRM: chi2={s['chi2_stat']:.3f} p={s['p_value']:.5f} "
        f"detected={s['srm_detected']} max_arm_dev={s['max_arm_share_deviation_pp']:.3f}pp"
    )
    for name, m in results["metrics"].items():
        if m["type"] == "binary":
            print(
                f"{name}: control={m['rate_control']:.4f} treatment={m['rate_treatment']:.4f} "
                f"diff={m['diff_pp']:+.3f}pp raw_p={m['p_raw']:.4f} holm_p={m['p_holm']:.4f}"
            )
        else:
            print(
                f"{name}: control={m['mean_control']:.3f} treatment={m['mean_treatment']:.3f} "
                f"diff={m['diff']:+.3f} raw_p={m['p_raw']:.4f} holm_p={m['p_holm']:.4f} "
                f"MW_p={m['mannwhitney_p_value']:.4f}"
            )
    print(f"decision: {results['decision']['recommended_arm']} "
          f"(ship gate_40={results['decision']['ship_gate_40']})")
    print(f"recommendation: {results['recommendation']}")
    print(f"wrote {args.out}")
    if not args.no_report:
        paths = report.write_cookie_cats_outputs(
            results,
            data_path=data_path,
            figures_dir=args.figures,
            report_path=args.report,
            make_figures=not args.no_figures,
        )
        print(f"wrote report: {paths['report_path']}")
        for fig in paths["figure_paths"]:
            print(f"wrote figure: {fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
