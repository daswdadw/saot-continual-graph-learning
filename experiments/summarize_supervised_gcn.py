"""Verify ten formal GCN runs and build tables on AutoDL."""
from pathlib import Path
import csv
import json
import math
import statistics
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def verify_gcn():
    rows = []
    paths = list((ROOT / "results/formal_gcn/gcn/CoraFull-CL").glob("*/seed_*/metrics.json"))
    assert len(paths) == 10, f"Expected 10 GCN metric files, found {len(paths)}"
    for scenario in ("class-il", "task-il"):
        for seed in range(42, 47):
            directory = ROOT / "results/formal_gcn/gcn/CoraFull-CL" / scenario / f"seed_{seed}"
            for filename in ("metrics.json", "performance_matrix.csv", "losses.csv",
                             "config.json", "checkpoint.pt", "provenance.json"):
                assert (directory / filename).stat().st_size > 0, (directory, filename)
            m = json.loads((directory / "metrics.json").read_text())
            config = json.loads((directory / "config.json").read_text())
            assert m["model"] == "supervised_gcn"
            assert m["seed"] == seed and m["scenario"] == scenario
            assert m["tasks"] == 35 and not m["smoke_test"] and not m["incomplete_run"]
            assert config["epochs"] == 100 and config["hidden_dim"] == 512
            a = np.loadtxt(directory / "performance_matrix.csv", delimiter=",")
            assert a.shape == (35, 35)
            lower = a[np.tril_indices(35)]
            assert np.isfinite(lower).all() and ((lower >= 0) & (lower <= 1)).all()
            ap = float(a[-1].mean())
            af = float(np.mean(a[-1, :-1] - np.diag(a)[:-1]))
            assert math.isclose(ap, m["average_performance"], abs_tol=1e-6)
            assert math.isclose(af, m["average_forgetting"], abs_tol=1e-6)
            with (directory / "losses.csv").open() as f:
                losses = list(csv.DictReader(f))
            assert len(losses) == 35 * 100
            assert all(math.isfinite(float(x["loss"])) for x in losses)
            assert {(int(x["task"]), int(x["epoch"])) for x in losses} == {
                (t, e) for t in range(35) for e in range(100)}
            rows.append(dict(model="Supervised_GCN", scenario=scenario, seed=seed,
                             AP=ap, AF=af, source=str(directory.relative_to(ROOT)),
                             protocol="supervised_direct_head"))
    return rows

def write_tables(rows, stem):
    table_dir = ROOT / "results/tables"
    table_dir.mkdir(exist_ok=True, parents=True)
    with (table_dir / (stem + "_runs.csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = []
    for name, scenario in sorted({(r["model"], r["scenario"]) for r in rows}):
        sub = [r for r in rows if (r["model"], r["scenario"]) == (name, scenario)]
        values = [[float(r[key]) for r in sub] for key in ("AP", "AF")]
        for v in values:
            assert all(math.isfinite(x) for x in v)
        summary.append(dict(model=name, scenario=scenario, n_seeds=len(sub),
                            AP_mean=statistics.mean(values[0]),
                            AP_std=statistics.stdev(values[0]) if len(sub)>1 else 0.,
                            AF_mean=statistics.mean(values[1]),
                            AF_std=statistics.stdev(values[1]) if len(sub)>1 else 0.))
    with (table_dir / (stem + "_summary.csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    return summary

def main():
    rows = verify_gcn()
    write_tables(rows, "gcn_formal")
    # Keep originals intact; the comparison table explicitly labels protocol differences.
    other_specs = [
        ("SAOT", "results/saot/CoraFull-CL", "frozen_encoder_probe"),
        ("GAE", "results/real_baselines/gae/CoraFull-CL", "frozen_encoder_probe"),
        ("Replay", "results/real_baselines/replay/CoraFull-CL", "supervised_encoder_probe"),
    ]
    for name, base, protocol in other_specs:
        for scenario in ("class-il", "task-il"):
            for seed in range(42, 47):
                p = ROOT / base / scenario / f"seed_{seed}" / "metrics.json"
                if not p.exists():
                    print("MISSING_COMPARISON", p)
                    continue
                m = json.loads(p.read_text())
                assert not m.get("smoke_test", False), p
                if "tasks" in m:
                    assert m["tasks"] == 35, p
                ap, af = float(m["average_performance"]), float(m["average_forgetting"])
                rows.append(dict(model=name, scenario=scenario, seed=seed,
                                 AP=ap, AF=af, source=str(p.parent.relative_to(ROOT)),
                                 protocol=protocol))
    summary = write_tables(rows, "comparison_with_supervised_gcn")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir = ROOT / "results/figures/formal_gcn_comparison"
    figdir.mkdir(parents=True, exist_ok=True)
    for scenario in ("class-il", "task-il"):
        sub = [r for r in summary if r["scenario"] == scenario]
        for metric in ("AP", "AF"):
            fig, ax = plt.subplots(figsize=(8, 5))
            labels = [f'{r["model"]}\n(n={r["n_seeds"]})' for r in sub]
            bars = ax.bar(labels, [r[metric+"_mean"] for r in sub],
                          yerr=[r[metric+"_std"] for r in sub], capsize=4,
                          color=["#607D8B", "#2E7D32", "#1565C0", "#8E24AA"][:len(sub)])
            ax.set_ylabel("Mean task accuracy (higher is better)" if metric == "AP"
                          else "Signed backward transfer (higher is better)")
            ax.set_title(f"CoraFull-CL {scenario}: {metric}")
            ax.axhline(0, color="black", linewidth=.6)
            ax.grid(axis="y", alpha=.2)
            fig.text(.5, .015, "Supervision and head/probe protocols differ; error bars are seed standard deviations.",
                     ha="center", fontsize=8)
            fig.tight_layout(rect=(0, .04, 1, 1))
            fig.savefig(figdir / f"{metric.lower()}_{scenario}.png", dpi=180)
            plt.close(fig)
    for row in summary:
        print(row)
    print("GCN_FORMAL_VERIFICATION_OK")
    print("Tables:", ROOT / "results/tables/comparison_with_supervised_gcn_summary.csv")

if __name__ == "__main__":
    main()

