from pathlib import Path
import numpy as np
import pandas as pd

old_file = Path(
    "results/Q12F6_six_model_comparison/results_192.csv"
)
new_file = Path(
    "results/Q12G_robustness_4graphs_3seeds/results.csv"
)
out = Path("results/Q12G2_final_consolidation")
out.mkdir(parents=True, exist_ok=True)

old = pd.read_csv(old_file)
new = pd.read_csv(new_file)

new["campaign"] = "Q12G_robustness_4graphs_3seeds"

models = [
    "q9_quantum_mp",
    "q9_quantum_nomp",
    "q9_classical_mp",
    "q9_classical_nomp",
    "q9_classical_matched_mp",
    "q9_classical_matched_nomp",
]

metrics = [
    "test_f1",
    "test_average_precision",
    "test_auroc",
]

pairs = [
    ("Quantum MP vs Matched MP",
     "q9_quantum_mp", "q9_classical_matched_mp"),
    ("Quantum MP vs Classical MP",
     "q9_quantum_mp", "q9_classical_mp"),
    ("Quantum noMP vs Matched noMP",
     "q9_quantum_nomp", "q9_classical_matched_nomp"),
    ("Quantum MP vs Quantum noMP",
     "q9_quantum_mp", "q9_quantum_nomp"),
    ("Matched MP vs Matched noMP",
     "q9_classical_matched_mp",
     "q9_classical_matched_nomp"),
]

target_graphs = {
    ("fMRI", "timeseries3"),
    ("fMRI", "timeseries4"),
    ("FinanceCPT",
     "random-rels_20_1C_returns30007000"),
    ("FinanceCPT",
     "random-rels_40_1_returns30007000"),
}

key = ["benchmark", "graph_id", "variant", "seed"]
group_key = ["benchmark", "graph_id", "seed"]

if len(old) != 192 or len(new) != 72:
    raise RuntimeError("Incorrect campaign sizes")

required = key + metrics + [
    "total_params",
    "training_seconds",
    "test_n_positive",
    "test_n_edges",
]

for name, block in [("old", old), ("new", new)]:
    missing = set(required) - set(block.columns)
    if missing:
        raise RuntimeError(
            f"{name}: missing columns {sorted(missing)}"
        )

if set(old["seed"]) != {11, 22}:
    raise RuntimeError("Old seeds are not 11 and 22")

if set(new["seed"]) != {33, 44, 55}:
    raise RuntimeError("New seeds are not 33, 44 and 55")

actual_targets = set(
    zip(new["benchmark"], new["graph_id"])
)
if actual_targets != target_graphs:
    raise RuntimeError("Unexpected Q12G graphs")

data = pd.concat([old, new], ignore_index=True)

if len(data) != 264:
    raise RuntimeError("Expected 264 runs")

if data.duplicated(key).any():
    raise RuntimeError("Duplicate graph/model/seed")

if set(data["variant"]) != set(models):
    raise RuntimeError("Unexpected model variants")

for col in metrics + [
    "total_params",
    "training_seconds",
    "test_n_positive",
    "test_n_edges",
]:
    data[col] = pd.to_numeric(data[col], errors="raise")

if not np.isfinite(
    data[metrics + ["total_params", "training_seconds"]]
    .to_numpy(dtype=float)
).all():
    raise RuntimeError("Non-finite metrics or costs")

if ((data[metrics] < 0) | (data[metrics] > 1)).any().any():
    raise RuntimeError("Invalid evaluation metric")

expected_params = {
    "q9_quantum_mp": 613,
    "q9_quantum_nomp": 345,
    "q9_classical_mp": 749,
    "q9_classical_nomp": 481,
    "q9_classical_matched_mp": 613,
    "q9_classical_matched_nomp": 345,
}

for variant, expected in expected_params.items():
    values = data.loc[
        data["variant"] == variant, "total_params"
    ]
    if not (values == expected).all():
        raise RuntimeError(
            f"Parameter mismatch: {variant}"
        )

# Every graph-seed group must contain six models.
for k, block in data.groupby(group_key):
    if len(block) != 6:
        raise RuntimeError(f"Incomplete group: {k}")
    if set(block["variant"]) != set(models):
        raise RuntimeError(f"Missing model: {k}")

    for field in ["test_n_positive", "test_n_edges"]:
        if block[field].nunique() != 1:
            raise RuntimeError(
                f"Inconsistent {field} for {k}"
            )

graph_seeds = data.groupby(
    ["benchmark", "graph_id"]
)["seed"].agg(lambda x: set(x))

if len(graph_seeds) != 16:
    raise RuntimeError("Expected 16 graph structures")

for graph_key, seeds in graph_seeds.items():
    expected = (
        {11, 22, 33, 44, 55}
        if graph_key in target_graphs
        else {11, 22}
    )
    if seeds != expected:
        raise RuntimeError(
            f"Seed coverage mismatch: {graph_key}"
        )

data.to_csv(out / "results_264.csv", index=False)

# Two distinct analysis scopes.
primary = data[data["seed"].isin([11, 22])].copy()

target_mask = [
    (b, g) in target_graphs
    for b, g in zip(data["benchmark"], data["graph_id"])
]
target = data.loc[target_mask].copy()

if len(primary) != 192 or len(target) != 120:
    raise RuntimeError("Incorrect analysis scope sizes")

scopes = {
    "primary_16graphs_2seeds": primary,
    "robustness_4graphs_5seeds": target,
}

model_rows = []
pair_rows = []
graph_rows = []
seed_rows = []

for scope_name, subset in scopes.items():

    # Each graph gets equal weight.
    graph_means = subset.groupby(
        ["benchmark", "graph_id", "variant"],
        as_index=False
    )[metrics + ["training_seconds"]].mean()

    graph_means["scope"] = scope_name
    graph_rows.append(graph_means)

    for benchmark, block in graph_means.groupby("benchmark"):

        # Model performance across graphs.
        for variant, model_block in block.groupby("variant"):
            record = {
                "scope": scope_name,
                "benchmark": benchmark,
                "variant": variant,
                "n_graphs": model_block["graph_id"].nunique(),
            }
            for metric in metrics:
                record[metric] = float(
                    model_block[metric].mean()
                )
            record["training_seconds"] = float(
                model_block["training_seconds"].mean()
            )
            model_rows.append(record)

        # Paired model comparisons.
        for label, a, b in pairs:
            left = block[
                block["variant"] == a
            ].set_index("graph_id").sort_index()

            right = block[
                block["variant"] == b
            ].set_index("graph_id").sort_index()

            if not left.index.equals(right.index):
                raise RuntimeError("Unmatched graphs")

            for metric in metrics:
                delta = left[metric] - right[metric]
                values = delta.to_numpy(dtype=float)

                pair_rows.append({
                    "scope": scope_name,
                    "benchmark": benchmark,
                    "comparison": label,
                    "metric": metric,
                    "n_graphs": len(values),
                    "mean_delta": float(values.mean()),
                    "median_delta": float(np.median(values)),
                    "wins": int((values > 1e-10).sum()),
                    "ties": int(
                        (np.abs(values) <= 1e-10).sum()
                    ),
                    "losses": int((values < -1e-10).sum()),
                })

# Within-graph paired comparisons across five seeds.
for (benchmark, graph_id), block in target.groupby(
    ["benchmark", "graph_id"]
):
    for label, a, b in pairs:
        left = block[
            block["variant"] == a
        ].set_index("seed").sort_index()

        right = block[
            block["variant"] == b
        ].set_index("seed").sort_index()

        if not left.index.equals(right.index):
            raise RuntimeError("Unmatched seeds")

        for metric in metrics:
            delta = left[metric] - right[metric]
            for seed, value in delta.items():
                seed_rows.append({
                    "benchmark": benchmark,
                    "graph_id": graph_id,
                    "comparison": label,
                    "metric": metric,
                    "seed": int(seed),
                    "delta": float(value),
                })

model_report = pd.DataFrame(model_rows)
pair_report = pd.DataFrame(pair_rows)
seed_report = pd.DataFrame(seed_rows)

model_report.to_csv(
    out / "model_performance.csv", index=False
)
pair_report.to_csv(
    out / "paired_comparisons.csv", index=False
)
seed_report.to_csv(
    out / "seed_level_differences.csv", index=False
)
pd.concat(graph_rows).to_csv(
    out / "graph_level_metrics.csv", index=False
)

print("========== Q12G2 FINAL CONSOLIDATION ==========")
print("Unique simulations:", len(data))
print("Distinct graph structures:", len(graph_seeds))
print("Architectures:", len(models))
print("Graph-seed groups:", data.groupby(group_key).ngroups)
print("Duplicates:", data.duplicated(key).sum())

print("\n========== ANALYSIS SCOPES ==========")
for scope_name, subset in scopes.items():
    print(
        scope_name,
        "runs =", len(subset),
        "graphs =", subset[
            ["benchmark", "graph_id"]
        ].drop_duplicates().shape[0]
    )

print("\n========== MODEL PERFORMANCE ==========")
print(
    model_report[[
        "scope", "benchmark", "variant",
        "test_f1", "test_average_precision",
        "test_auroc"
    ]].round(4).to_string(index=False)
)

print("\n========== MATCHED COMPARISONS ==========")
focus = pair_report[
    pair_report["comparison"] == "Quantum MP vs Matched MP"
]
print(
    focus[[
        "scope", "benchmark", "metric",
        "n_graphs", "mean_delta",
        "wins", "ties", "losses"
    ]].round(4).to_string(index=False)
)

print("\n========== FIVE-SEED AP DIFFERENCES ==========")
focus_seed = seed_report[
    (seed_report["comparison"] == "Quantum MP vs Matched MP")
    & (seed_report["metric"] == "test_average_precision")
]
print(
    focus_seed.groupby(
        ["benchmark", "graph_id"]
    )["delta"].agg(
        ["mean", "std", "min", "max"]
    ).round(4).to_string()
)

print("\nNo inferential significance is claimed.")
print("Robustness scope contains only four selected graphs.")
print("\nSaved:", out)
print("========== Q12G2 COMPLETED ==========")
