"""Aggregate real GAE/Replay baseline metrics across seeds."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


def aggregate(root: Path, output: Path) -> None:
    rows = []
    for metrics_path in sorted(root.glob("*/CoraFull-CL/*/seed_*/metrics.json")):
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        rows.append({
            "model": data["model"],
            "scenario": data["scenario"],
            "seed": data["seed"],
            "average_performance": data["average_performance"],
            "average_forgetting": data["average_forgetting"],
            "final_loss": data["final_loss"],
        })
    if not rows:
        raise FileNotFoundError(f"No metrics.json found under {root}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for model in sorted({row["model"] for row in rows}):
        for scenario in ("class-il", "task-il"):
            subset = [row for row in rows if row["model"] == model and row["scenario"] == scenario]
            if not subset:
                continue
            aps = [float(row["average_performance"]) for row in subset]
            afs = [float(row["average_forgetting"]) for row in subset]
            print(f"{model} {scenario}: AP={statistics.mean(aps):.6f} +/- {statistics.stdev(aps) if len(aps) > 1 else 0.0:.6f}; AF={statistics.mean(afs):.6f} +/- {statistics.stdev(afs) if len(afs) > 1 else 0.0:.6f}; n={len(subset)}")
    print(f"saved {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results/real_baselines"))
    parser.add_argument("--output", type=Path, default=Path("results/real_baselines/summary.csv"))
    args = parser.parse_args()
    aggregate(args.root, args.output)


if __name__ == "__main__":
    main()
