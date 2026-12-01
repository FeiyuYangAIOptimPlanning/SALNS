from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    parser = argparse.ArgumentParser(description='Summarize paired benchmark runs.')
    parser.add_argument(
        "--run-results", type=Path,
        default=ROOT / "results" / "generated" / "full" / "run_results.csv",
    )
    parser.add_argument(
        "--out", type=Path,
        default=ROOT / "results" / "generated" / "full",
    )
    parser.add_argument("--featured-instance", default="instance_20260110")
    parser.add_argument("--featured-profile", default="emergency")
    return parser.parse_args()


def main():
    args = parse_args()
    data = pd.read_csv(args.run_results)
    data["method"] = data["method"].replace({"assl": "s_alns"})
    required = {"profile", "instance", "method", "seed", "objective"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"run results missing columns: {sorted(missing)}")
    if "valid" in data and not data["valid"].all():
        raise ValueError("run results contain invalid solutions")
    if "unserved" in data and int(data["unserved"].max()) != 0:
        raise ValueError("run results contain unserved customers")

    pivot = data.pivot_table(
        index=["profile", "instance", "seed"], columns="method",
        values="objective", aggfunc="first",
    ).dropna(subset=["baseline", "s_alns"])
    paired = pivot.reset_index().rename(columns={
        "baseline": "baseline_objective",
        "s_alns": "s_alns_objective",
    })
    paired["delta"] = paired["s_alns_objective"] - paired["baseline_objective"]
    paired["delta_pct"] = 100.0 * paired["delta"] / paired["baseline_objective"]
    paired["s_alns_better"] = paired["delta"] < 0

    grouped = paired.assign(reduction_pct=-paired["delta_pct"]).groupby(
        ["profile", "instance"], as_index=False
    )
    summary = grouped.agg(
        mean_reduction_pct=("reduction_pct", "mean"),
        std_reduction_pct=("reduction_pct", "std"),
        min_reduction_pct=("reduction_pct", "min"),
        max_reduction_pct=("reduction_pct", "max"),
        wins=("s_alns_better", "sum"),
        seeds=("seed", "count"),
    )
    summary["s_alns_better_on_mean"] = summary["mean_reduction_pct"] > 0
    summary["featured"] = (
        (summary["instance"] == args.featured_instance)
        & (summary["profile"] == args.featured_profile)
    )

    profile_summary = (
        paired.assign(reduction_pct=-paired["delta_pct"])
        .groupby("profile", as_index=False)
        .agg(
            paired_runs=("seed", "count"),
            s_alns_wins=("s_alns_better", "sum"),
            mean_baseline_objective=("baseline_objective", "mean"),
            mean_s_alns_objective=("s_alns_objective", "mean"),
            mean_reduction_pct=("reduction_pct", "mean"),
            median_reduction_pct=("reduction_pct", "median"),
        )
    )

    args.out.mkdir(parents=True, exist_ok=True)
    paired.to_csv(args.out / "paired_method_comparison.csv", index=False)
    summary.to_csv(args.out / "figure1_summary.csv", index=False)
    profile_summary.to_csv(args.out / "profile_summary.csv", index=False)
    print(profile_summary.to_string(index=False))


if __name__ == "__main__":
    main()
