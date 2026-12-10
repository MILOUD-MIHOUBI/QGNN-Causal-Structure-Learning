from pathlib import Path
import numpy as np
import pandas as pd

old_path = Path("results/Q12_consolidated/results_128.csv")
new_path = Path(
    "results/Q12F_matched_full_16graphs/results.csv"
)
out = Path("results/Q12F6_six_model_comparison")
out.mkdir(parents=True, exist_ok=True)

old = pd.read_csv(old_path)
new = pd.read_csv(new_path)

new["campaign"] = "Q12F_matched_full_16graphs"

data = pd.concat([old, new], ignore_index=True)

key = ["benchmark", "graph_id", "variant", "seed"]

variants = [
    "q9_quantum_mp",
    "q9_classical_matched_mp",
    "q9_classical_mp",
    "q9_quantum_nomp",
    "q9_classical_matched_nomp",
    "q9_classical_nomp",
]

metrics = [
    "test_f1",
    "test_average_precision",
    "test_auroc",
]

required = key + metrics + [
    "total_params",
    "training_seconds",
]

missing = [c for c in required if c not in data.columns]
if missing:
    raise RuntimeError(f"Missing columns: {missing}")

if len(data) != 192:
    raise RuntimeError(f"Expected 192 runs, got {len(data)}")

if data.duplicated(key).any():
    raise RuntimeError("Duplicate run detected")

if set(data["variant"]) != set(variants):
    raise RuntimeError("Unexpected variants")

if set(data["seed"]) != {11, 22}:
    raise RuntimeError("Unexpected seeds")

groups = data.groupby(["benchmark", "graph_id", "seed"])

for group_key, block in groups:
    if set(block["variant"]) != set(variants):
        raise RuntimeError(f"Incomplete group: {group_key}")

    if len(block) != 6:
        raise RuntimeError(f"Duplicate model: {group_key}")

graphs = data[["benchmark", "graph_id"]].drop_duplicates()

if len(graphs) != 16:
    raise RuntimeError("Expected 16 graphs")

for column in metrics + ["total_params", "training_seconds"]:
    data[column] = pd.to_numeric(
        data[column], errors="raise"
    )

if not np.isfinite(
    data[metrics + ["total_params", "training_seconds"]]
    .to_numpy(dtype=float)
).all():
    raise RuntimeError("Non-finite values detected")

expected_params = {
    "q9_quantum_mp": 613,
    "q9_classical_matched_mp": 613,
    "q9_classical_mp": 749,
    "q9_quantum_nomp": 345,
    "q9_classical_matched_nomp": 345,
    "q9_classical_nomp": 481,
}

for variant, nparams in expected_params.items():
    values = data.loc[
        data["variant"] == variant, "total_params"
    ]
    if not (values == nparams).all():
        raise RuntimeError(
            f"Parameter mismatch for {variant}"
        )

data.to_csv(out / "results_192.csv", index=False)

# Average seeds within each graph.
by_graph = (
    data.groupby(
        ["benchmark", "graph_id", "variant"],
        as_index=False
    )[metrics + ["training_seconds", "total_params"]]
    .mean()
)

by_graph.to_csv(
    out / "summary_by_graph.csv", index=False
)

# Each graph has equal weight within its benchmark.
summary = (
    by_graph.groupby(
        ["benchmark", "variant"],
        as_index=False
    )[metrics + ["training_seconds", "total_params"]]
    .mean()
)

summary.to_csv(
    out / "summary_by_benchmark.csv", index=False
)

comparisons = [
    (
        "Quantum MP - Classical Matched MP",
        "q9_quantum_mp",
        "q9_classical_matched_mp"
    ),
    (
        "Quantum noMP - Classical Matched noMP",
        "q9_quantum_nomp",
        "q9_classical_matched_nomp"
    ),
    (
        "Quantum MP - Classical MP",
        "q9_quantum_mp",
        "q9_classical_mp"
    ),
    (
        "Quantum MP - Quantum noMP",
        "q9_quantum_mp",
        "q9_quantum_nomp"
    ),
    (
        "Classical Matched MP - Matched noMP",
        "q9_classical_matched_mp",
        "q9_classical_matched_nomp"
    ),
]

rng = np.random.default_rng(2026)
paired_rows = []
detail_rows = []

for benchmark, block in by_graph.groupby("benchmark"):
    for label, model_a, model_b in comparisons:
        a = block[block["variant"] == model_a]
        b = block[block["variant"] == model_b]

        joined = a.merge(
            b,
            on=["benchmark", "graph_id"],
            suffixes=("_a", "_b"),
            validate="one_to_one"
        )

        expected_n = 7 if benchmark == "fMRI" else 9
        if len(joined) != expected_n:
            raise RuntimeError(
                f"Incomplete comparison: {benchmark}, {label}"
            )

        for metric in metrics:
            delta = (
                joined[f"{metric}_a"]
                - joined[f"{metric}_b"]
            ).to_numpy(dtype=float)

            # Graph-level exploratory bootstrap.
            bootstrap = rng.choice(
                delta,
                size=(20000, len(delta)),
                replace=True
            ).mean(axis=1)

            low, high = np.quantile(
                bootstrap, [0.025, 0.975]
            )

            paired_rows.append({
                "benchmark": benchmark,
                "comparison": label,
                "metric": metric,
                "n_graphs": len(delta),
                "mean_delta": float(delta.mean()),
                "median_delta": float(np.median(delta)),
                "ci95_low": float(low),
                "ci95_high": float(high),
                "wins": int((delta > 1e-10).sum()),
                "ties": int(
                    (np.abs(delta) <= 1e-10).sum()
                ),
                "losses": int((delta < -1e-10).sum()),
            })

            for graph_id, value in zip(
                joined["graph_id"], delta
            ):
                detail_rows.append({
                    "benchmark": benchmark,
                    "graph_id": graph_id,
                    "comparison": label,
                    "metric": metric,
                    "delta": float(value),
                })

paired = pd.DataFrame(paired_rows)

paired.to_csv(
    out / "paired_six_models.csv", index=False
)

pd.DataFrame(detail_rows).to_csv(
    out / "paired_by_graph.csv", index=False
)

print("\n========== Q12F6 FINAL REPORT ==========")
print("Runs:", len(data))
print("Graphs:", len(graphs))
print("Models:", data["variant"].nunique())
print("Graph-seed groups:", len(groups))
print("Duplicates:", data.duplicated(key).sum())

print("\n========== MODEL PERFORMANCE ==========")

print(
    summary[[
        "benchmark",
        "variant",
        "test_f1",
        "test_average_precision",
        "test_auroc",
        "training_seconds",
        "total_params"
    ]].round(4).to_string(index=False)
)

print("\n========== MATCHED COMPARISONS ==========")

selected = paired[
    paired["comparison"].isin([
        "Quantum MP - Classical Matched MP",
        "Quantum noMP - Classical Matched noMP"
    ])
]

print(
    selected[[
        "benchmark",
        "comparison",
        "metric",
        "mean_delta",
        "ci95_low",
        "ci95_high",
        "wins",
        "ties",
        "losses"
    ]].round(4).to_string(index=False)
)

print("\nBootstrap intervals are exploratory.")
print("Only 2 seeds per graph.")
print("Graph dependencies may affect uncertainty.")
print("\nSaved:", out)
print("========== Q12F6 COMPLETED ==========")
