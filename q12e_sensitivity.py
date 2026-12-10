from pathlib import Path
import numpy as np
import pandas as pd

source = Path("results/Q12_consolidated/results_128.csv")
out = Path("results/Q12E_sensitivity")
out.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(source)

metrics = [
    "test_f1",
    "test_average_precision",
    "test_auroc",
]

variants = [
    "q9_quantum_mp",
    "q9_quantum_nomp",
    "q9_classical_mp",
    "q9_classical_nomp",
]

# Verify complete graph-seed comparisons.
group_cols = ["benchmark", "graph_id", "seed"]
counts = df.groupby(group_cols)["variant"].agg(
    ["count", "nunique"]
)
assert (counts["count"] == 4).all()
assert (counts["nunique"] == 4).all()

# Average seeds within graph before comparing graphs.
by_graph = df.groupby(
    ["benchmark", "graph_id", "variant"],
    as_index=False
).agg({
    "test_f1": "mean",
    "test_average_precision": "mean",
    "test_auroc": "mean",
    "test_n_positive": "first",
    "test_n_edges": "first",
})

conditions = {
    "all_graphs": by_graph,
    "at_least_3_positive": by_graph[
        by_graph["test_n_positive"] >= 3
    ],
}

records = []

for condition, subset in conditions.items():
    for benchmark, block in subset.groupby("benchmark"):
        for metric in metrics:
            wide = block.pivot(
                index="graph_id",
                columns="variant",
                values=metric
            ).reindex(columns=variants)

            if wide.isna().any().any():
                raise ValueError("Incomplete paired data")

            for variant in variants:
                values = wide[variant].to_numpy()

                records.append({
                    "condition": condition,
                    "benchmark": benchmark,
                    "metric": metric,
                    "model": variant,
                    "n_graphs": len(values),
                    "mean": values.mean(),
                    "median": np.median(values),
                })

            comparisons = [
                ("quantum_mp_minus_classical_mp",
                 "q9_quantum_mp", "q9_classical_mp"),
                ("quantum_mp_minus_quantum_nomp",
                 "q9_quantum_mp", "q9_quantum_nomp"),
            ]

            for label, a, b in comparisons:
                delta = (wide[a] - wide[b]).to_numpy()

                records.append({
                    "condition": condition,
                    "benchmark": benchmark,
                    "metric": metric,
                    "model": label,
                    "n_graphs": len(delta),
                    "mean": delta.mean(),
                    "median": np.median(delta),
                    "wins": int((delta > 1e-10).sum()),
                    "ties": int((abs(delta) <= 1e-10).sum()),
                    "losses": int((delta < -1e-10).sum()),
                })

report = pd.DataFrame(records)

report.to_csv(
    out / "sensitivity_summary.csv",
    index=False
)

print("========== Q12E SENSITIVITY ==========")

for metric in metrics:
    print("\nMETRIC:", metric)

    selected = report[
        (report["metric"] == metric) &
        (report["model"].isin([
            "quantum_mp_minus_classical_mp",
            "quantum_mp_minus_quantum_nomp",
        ]))
    ]

    print(selected[[
        "condition", "benchmark", "model",
        "n_graphs", "mean", "median",
        "wins", "ties", "losses"
    ]].round(4).to_string(index=False))

print("\nGRAPH COVERAGE:")

for condition, subset in conditions.items():
    unique_graphs = subset[
        ["benchmark", "graph_id"]
    ].drop_duplicates()
    print(condition, len(unique_graphs), "graphs")
    print(
        unique_graphs.groupby("benchmark").size().to_string()
    )

print("\nSaved:", out)
print("========== Q12E COMPLETED ==========")
