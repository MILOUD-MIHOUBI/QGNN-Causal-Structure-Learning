from pathlib import Path
from collections import Counter
import pandas as pd

campaigns = {
    "Q10": Path("results/Q10_pilot_2graphs_2seeds/results.csv"),
    "Q11C": Path("results/Q11C_diverse_structures_pilot/results.csv"),
    "Q11F_batch1": Path("results/Q11F_remaining_structures_batch1/results.csv"),
    "Q11F_batch2": Path("results/Q11F_remaining_structures_batch2/results.csv"),
}

output = Path("results/Q12_consolidated")
output.mkdir(parents=True, exist_ok=True)

frames = []

for name, path in campaigns.items():
    if not path.is_file():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    df["campaign"] = name

    print(f"{name}: {len(df)} runs")
    frames.append(df)

data = pd.concat(frames, ignore_index=True)

key = ["benchmark", "graph_id", "variant", "seed"]

duplicates = data.duplicated(key, keep=False)

if duplicates.any():
    print(data.loc[duplicates, key + ["campaign"]])
    raise RuntimeError("Duplicate experimental runs")

expected_variants = {
    "q9_quantum_mp",
    "q9_quantum_nomp",
    "q9_classical_mp",
    "q9_classical_nomp",
}

if set(data["variant"]) != expected_variants:
    raise RuntimeError("Unexpected model variants")

if set(data["seed"]) != {11, 22}:
    raise RuntimeError("Unexpected seeds")

graphs = data[["benchmark", "graph_id"]].drop_duplicates()

if len(data) != 128 or len(graphs) != 16:
    raise RuntimeError(
        f"Unexpected coverage: {len(data)} runs, "
        f"{len(graphs)} graphs"
    )

for _, group in data.groupby(["benchmark", "graph_id"]):
    if len(group) != 8:
        raise RuntimeError("Incomplete graph coverage")

data.to_csv(output / "results_128.csv", index=False)

metrics = [
    "test_f1",
    "test_auroc",
    "test_average_precision",
    "training_seconds",
    "total_params",
]

by_graph = (
    data.groupby(
        ["benchmark", "graph_id", "variant"],
        as_index=False
    )[metrics]
    .mean()
)

by_graph.to_csv(
    output / "summary_by_graph.csv", index=False
)

by_benchmark = (
    by_graph.groupby(
        ["benchmark", "variant"],
        as_index=False
    )[metrics]
    .agg({
        "test_f1": ["mean", "std"],
        "test_auroc": ["mean", "std"],
        "test_average_precision": ["mean", "std"],
        "training_seconds": "mean",
        "total_params": "mean",
    })
)

by_benchmark.columns = [
    "_".join(x).strip("_")
    for x in by_benchmark.columns.to_flat_index()
]

by_benchmark.to_csv(
    output / "summary_by_benchmark.csv", index=False
)

print("\n========== Q12 CONSOLIDATION ==========")
print("Total runs:", len(data))
print("Distinct graphs:", len(graphs))
print("Variants:", data["variant"].nunique())
print("Seeds:", sorted(data["seed"].unique()))
print("Duplicate runs:", int(duplicates.sum()))

print("\nBenchmark counts:")
print(data.groupby("benchmark").size().to_string())

print("\nMean test metrics by benchmark:")
print(
    by_benchmark[
        [
            "benchmark",
            "variant",
            "test_f1_mean",
            "test_average_precision_mean",
            "test_auroc_mean",
        ]
    ].round(4).to_string(index=False)
)

print("\nSaved:", output)
print("========== Q12A COMPLETED ==========")
