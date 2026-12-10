from pathlib import Path
import numpy as np
import pandas as pd

src = Path(
    "results/Q12F6_six_model_comparison/results_192.csv"
)
out = Path("results/Q12F7_matched_robustness")
out.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(src)

metrics = [
    "test_f1",
    "test_average_precision",
    "test_auroc",
]

comparisons = [
    (
        "Quantum MP vs Matched MP",
        "q9_quantum_mp",
        "q9_classical_matched_mp",
    ),
    (
        "Quantum MP vs Classical MP",
        "q9_quantum_mp",
        "q9_classical_mp",
    ),
    (
        "Quantum noMP vs Matched noMP",
        "q9_quantum_nomp",
        "q9_classical_matched_nomp",
    ),
]

if len(df) != 192:
    raise RuntimeError("Expected 192 runs")

key = ["benchmark", "graph_id", "variant", "seed"]

if df.duplicated(key).any():
    raise RuntimeError("Duplicate runs")

# Ensure test sizes and positive counts are consistent
# across all variants and seeds of each graph.
consistency = df.groupby(
    ["benchmark", "graph_id"]
)[["test_n_edges", "test_n_positive"]].nunique()

if (consistency > 1).any().any():
    raise RuntimeError("Inconsistent test labels or sizes")

by_graph = df.groupby(
    ["benchmark", "graph_id", "variant"],
    as_index=False,
).agg({
    **{m: "mean" for m in metrics},
    "test_n_positive": "first",
    "test_n_edges": "first",
})

rows = []
details = []

for benchmark, block in by_graph.groupby("benchmark"):
    for label, model_a, model_b in comparisons:
        a = block[
            block["variant"] == model_a
        ].set_index("graph_id")

        b = block[
            block["variant"] == model_b
        ].set_index("graph_id")

        if set(a.index) != set(b.index):
            raise RuntimeError(
                f"Missing paired graphs: {benchmark} {label}"
            )

        a = a.sort_index()
        b = b.reindex(a.index)

        npositive = a["test_n_positive"]

        for metric in metrics:
            delta = a[metric] - b[metric]

            for graph_id, value in delta.items():
                details.append({
                    "benchmark": benchmark,
                    "graph_id": graph_id,
                    "comparison": label,
                    "metric": metric,
                    "n_positive": int(npositive.loc[graph_id]),
                    "delta": float(value),
                })

            conditions = {
                "all_graphs": delta,
                "at_least_3_positive": delta[
                    npositive >= 3
                ],
            }

            for condition, values in conditions.items():
                arr = values.to_numpy(dtype=float)
                n = len(arr)

                if n == 0:
                    continue

                mean = float(arr.mean())

                if n >= 2:
                    loo = (arr.sum() - arr) / (n - 1)
                    loo_min = float(loo.min())
                    loo_max = float(loo.max())
                    influence = np.abs(loo - mean)
                    most_influential = values.index[
                        int(np.argmax(influence))
                    ]
                else:
                    loo_min = np.nan
                    loo_max = np.nan
                    most_influential = ""

                rows.append({
                    "benchmark": benchmark,
                    "comparison": label,
                    "metric": metric,
                    "condition": condition,
                    "n_graphs": n,
                    "mean_delta": mean,
                    "median_delta": float(np.median(arr)),
                    "wins": int((arr > 1e-10).sum()),
                    "ties": int((np.abs(arr) <= 1e-10).sum()),
                    "losses": int((arr < -1e-10).sum()),
                    "loo_min": loo_min,
                    "loo_max": loo_max,
                    "most_influential_graph": most_influential,
                })

summary = pd.DataFrame(rows)
detail = pd.DataFrame(details)

summary.to_csv(
    out / "robustness_summary.csv",
    index=False
)

detail.to_csv(
    out / "graph_level_deltas.csv",
    index=False
)

print("========== Q12F7 ROBUSTNESS REPORT ==========")

for benchmark in ["FinanceCPT", "fMRI"]:
    print("\nBENCHMARK:", benchmark)

    selected = summary[
        (summary["benchmark"] == benchmark)
        & (
            summary["comparison"]
            == "Quantum MP vs Matched MP"
        )
    ]

    print(
        selected[[
            "metric",
            "condition",
            "n_graphs",
            "mean_delta",
            "wins",
            "ties",
            "losses",
            "loo_min",
            "loo_max",
        ]].round(4).to_string(index=False)
    )

print("\nFINANCECPT: AP DIFFERENCE BY GRAPH")

selected = detail[
    (detail["benchmark"] == "FinanceCPT")
    & (
        detail["comparison"]
        == "Quantum MP vs Matched MP"
    )
    & (detail["metric"] == "test_average_precision")
].sort_values("delta", ascending=False)

print(
    selected[[
        "graph_id",
        "n_positive",
        "delta"
    ]].round(4).to_string(index=False)
)

print("\nSaved:", out)
print("========== Q12F7 COMPLETED ==========")
