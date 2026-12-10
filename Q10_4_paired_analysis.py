from pathlib import Path
import csv
import sys
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

root = Path(sys.argv[1])
out = root / "results" / "Q10_PR_AUC_AUDIT"
source = out / "q10_pr_auc_final_192.csv"

if not source.exists():
    raise SystemExit("Missing Q10.3 final CSV")

def save_csv(filename, rows):
    path = out / filename
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Saved:", path)

with source.open("r", encoding="utf-8-sig", newline="") as f:
    data = list(csv.DictReader(f))

if len(data) != 192:
    raise SystemExit("Expected exactly 192 validated runs")

names = {
    "q9_classical_mp": "Classical + MP",
    "q9_classical_nomp": "Classical / no MP",
    "q9_classical_matched_mp": "Matched + MP",
    "q9_classical_matched_nomp": "Matched / no MP",
    "q9_quantum_mp": "Quantum + MP",
    "q9_quantum_nomp": "Quantum / no MP",
}

variants = list(names)
benchmarks = ["FinanceCPT", "fMRI"]

# Aggregate both seeds within each graph.
graph_values = defaultdict(list)

for r in data:
    k = (r["benchmark"], r["graph_id"], r["variant"])
    graph_values[k].append(float(r["test_pr_auc_trapezoidal"]))

graph_rows = []
for (benchmark, graph_id, variant), values in sorted(graph_values.items()):
    if len(values) != 2:
        raise SystemExit(f"Expected 2 seeds for {benchmark}/{graph_id}/{variant}")

    graph_rows.append({
        "benchmark": benchmark,
        "graph_id": graph_id,
        "variant": variant,
        "mean_seed_pr_auc": float(np.mean(values)),
        "sd_seed_pr_auc": float(np.std(values, ddof=1)),
        "n_seeds": len(values)
    })

save_csv("q10_4_graph_level.csv", graph_rows)

# Verify six variants per graph.
matrix = defaultdict(dict)
for r in graph_rows:
    matrix[(r["benchmark"], r["graph_id"])][r["variant"]] = r["mean_seed_pr_auc"]

for k, values in matrix.items():
    if set(values) != set(variants):
        raise SystemExit(f"Incomplete graph comparison: {k}")

summary = []

for benchmark in benchmarks:
    for variant in variants:
        values = np.array([
            r["mean_seed_pr_auc"]
            for r in graph_rows
            if r["benchmark"] == benchmark and r["variant"] == variant
        ])

        summary.append({
            "benchmark": benchmark,
            "variant": variant,
            "n_graphs": len(values),
            "mean": float(values.mean()),
            "sd_between_graphs": float(values.std(ddof=1)),
            "median": float(np.median(values)),
            "min": float(values.min()),
            "max": float(values.max())
        })

save_csv("q10_4_graph_level_summary.csv", summary)

# Graph-paired differences.
comparisons = [
    ("q9_quantum_mp", "q9_classical_mp"),
    ("q9_quantum_mp", "q9_classical_matched_mp"),
    ("q9_quantum_nomp", "q9_classical_nomp"),
    ("q9_quantum_nomp", "q9_classical_matched_nomp"),
    ("q9_quantum_mp", "q9_quantum_nomp"),
]

paired = []

for benchmark in benchmarks:
    graphs = sorted(g for b, g in matrix if b == benchmark)

    for model_a, model_b in comparisons:
        differences = np.array([
            matrix[(benchmark, g)][model_a] -
            matrix[(benchmark, g)][model_b]
            for g in graphs
        ])

        paired.append({
            "benchmark": benchmark,
            "model_a": model_a,
            "model_b": model_b,
            "n_graphs": len(graphs),
            "mean_difference_A_minus_B": float(differences.mean()),
            "median_difference": float(np.median(differences)),
            "sd_difference": float(differences.std(ddof=1)),
            "wins_A": int(np.sum(differences > 1e-12)),
            "ties": int(np.sum(np.abs(differences) <= 1e-12)),
            "wins_B": int(np.sum(differences < -1e-12))
        })

save_csv("q10_4_paired_comparisons.csv", paired)

# Publication figures: one independent figure per benchmark.
for benchmark in benchmarks:
    subset = [
        next(r for r in summary
             if r["benchmark"] == benchmark and r["variant"] == v)
        for v in variants
    ]

    means = np.array([r["mean"] for r in subset])
    sds = np.array([r["sd_between_graphs"] for r in subset])

    fig, ax = plt.subplots(figsize=(9, 5.2))
    x = np.arange(len(variants))

    ax.bar(x, means, width=0.65, label="Mean PR-AUC")
    ax.errorbar(
        x, means, yerr=sds,
        fmt="none", capsize=4,
        ecolor="black", linewidth=1.2
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [names[v] for v in variants],
        rotation=25, ha="right"
    )
    ax.set_ylabel("Trapezoidal PR-AUC")
    ax.set_title(
        f"{benchmark}: graph-level PR-AUC (mean +/- SD)"
    )
    ax.set_ylim(0, max(1.0, float(np.max(means + sds)) * 1.1))
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    fig.tight_layout()

    for extension in ("png", "pdf"):
        path = out / f"q10_4_pr_auc_{benchmark}.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print("Saved:", path)

    plt.close(fig)

print("\n=== Q10.4 SUMMARY ===")
for r in summary:
    print(
        r["benchmark"], names[r["variant"]],
        "graphs:", r["n_graphs"],
        "mean:", round(r["mean"], 5),
        "SD:", round(r["sd_between_graphs"], 5)
    )

print("\n=== PAIRED MODEL COMPARISONS ===")
for r in paired:
    print(
        r["benchmark"],
        names[r["model_a"]], "vs", names[r["model_b"]],
        "delta:", round(r["mean_difference_A_minus_B"], 5),
        "wins:", r["wins_A"], "/", r["n_graphs"]
    )

print("\nQ10.4 COMPLETED - NO TRAINING")
