from pathlib import Path
import pandas as pd
import numpy as np

source = Path("results/Q12_consolidated/results_128.csv")
out = Path("results/Q12_paired_analysis")
out.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(source)

metrics = [
    "test_f1",
    "test_average_precision",
    "test_auroc",
]

comparisons = [
    ("Quantum MP vs Classical MP",
     "q9_quantum_mp", "q9_classical_mp"),
    ("Quantum MP vs Quantum noMP",
     "q9_quantum_mp", "q9_quantum_nomp"),
    ("Classical MP vs Classical noMP",
     "q9_classical_mp", "q9_classical_nomp"),
    ("Quantum noMP vs Classical noMP",
     "q9_quantum_nomp", "q9_classical_nomp"),
]

# Average seeds within each distinct structure.
by_graph = (
    df.groupby(
        ["benchmark", "graph_id", "variant"],
        as_index=False
    )[metrics].mean()
)

rng = np.random.default_rng(2026)
rows = []
details = []

for benchmark in sorted(by_graph["benchmark"].unique()):
    data = by_graph[by_graph["benchmark"] == benchmark]

    for label, model_a, model_b in comparisons:
        a = data[data["variant"] == model_a]
        b = data[data["variant"] == model_b]

        merged = a.merge(
            b,
            on=["benchmark", "graph_id"],
            suffixes=("_a", "_b"),
            validate="one_to_one"
        )

        for metric in metrics:
            diff = (
                merged[f"{metric}_a"]
                - merged[f"{metric}_b"]
            ).to_numpy(dtype=float)

            if not np.isfinite(diff).all():
                raise ValueError(
                    f"Nonfinite metric: {benchmark} {metric}"
                )

            n = len(diff)
            mean_delta = float(diff.mean())

            # Descriptive cluster bootstrap over graphs.
            samples = rng.choice(
                diff, size=(10000, n), replace=True
            )
            boot_means = samples.mean(axis=1)
            low, high = np.quantile(
                boot_means, [0.025, 0.975]
            )

            rows.append({
                "benchmark": benchmark,
                "comparison": label,
                "metric": metric,
                "n_graphs": n,
                "mean_delta": mean_delta,
                "ci95_low": float(low),
                "ci95_high": float(high),
                "wins": int((diff > 1e-10).sum()),
                "ties": int((np.abs(diff) <= 1e-10).sum()),
                "losses": int((diff < -1e-10).sum()),
            })

            for graph, value in zip(
                merged["graph_id"], diff
            ):
                details.append({
                    "benchmark": benchmark,
                    "graph_id": graph,
                    "comparison": label,
                    "metric": metric,
                    "delta": float(value)
                })

summary = pd.DataFrame(rows)
summary.to_csv(
    out / "paired_summary.csv", index=False
)

pd.DataFrame(details).to_csv(
    out / "paired_by_graph.csv", index=False
)

print("========== Q12B PAIRED ANALYSIS ==========")

for benchmark in sorted(summary["benchmark"].unique()):
    print("\nBENCHMARK:", benchmark)

    sub = summary[
        (summary["benchmark"] == benchmark)
        & (summary["metric"] == "test_f1")
    ]

    print(
        sub[[
            "comparison",
            "n_graphs",
            "mean_delta",
            "ci95_low",
            "ci95_high",
            "wins",
            "ties",
            "losses"
        ]].round(4).to_string(index=False)
    )

print("\nSaved:", out)
print("NOTE: bootstrap intervals are exploratory")
print("NOTE: graphs may share generative dependencies")
print("========== Q12B COMPLETED ==========")
