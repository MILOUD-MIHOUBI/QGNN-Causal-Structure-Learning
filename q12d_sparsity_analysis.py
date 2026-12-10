from pathlib import Path
import pandas as pd
import numpy as np

src = Path("results/Q12_consolidated/results_128.csv")
out = Path("results/Q12D_sparsity_analysis")
out.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(src)

required = [
    "benchmark", "graph_id", "variant", "seed",
    "n_vars", "test_n_positive", "test_n_edges",
    "test_f1", "test_average_precision", "test_auroc"
]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

if (df["test_n_edges"] <= 0).any():
    raise ValueError("Invalid test partition size")

if (df["test_n_positive"] > df["test_n_edges"]).any():
    raise ValueError("Invalid positive edge counts")

df["test_prevalence"] = (
    df["test_n_positive"] / df["test_n_edges"]
)

# AP lift relative to positive prevalence.
df["ap_lift"] = np.where(
    df["test_prevalence"] > 0,
    df["test_average_precision"] / df["test_prevalence"],
    np.nan
)

df["ap_minus_prevalence"] = (
    df["test_average_precision"] - df["test_prevalence"]
)

columns = [
    "test_f1", "test_average_precision", "test_auroc",
    "test_prevalence", "ap_lift", "ap_minus_prevalence"
]

by_graph = (
    df.groupby(
        ["benchmark", "graph_id", "variant"],
        as_index=False
    )[columns]
    .mean()
)

by_graph.to_csv(
    out / "metrics_by_graph.csv", index=False
)

overview = (
    df.groupby(["benchmark", "variant"], as_index=False)
    [columns]
    .mean()
)

overview.to_csv(
    out / "sparsity_overview.csv", index=False
)

print("========== Q12D SPARSITY DIAGNOSTIC ==========")

print("\nAVERAGE METRICS:")
print(overview.round(4).to_string(index=False))

print("\nGRAPH-LEVEL AP LIFT:")
print(
    by_graph[
        by_graph["variant"] == "q9_quantum_mp"
    ][[
        "benchmark", "graph_id",
        "test_prevalence", "test_average_precision",
        "ap_lift", "test_auroc"
    ]].round(4).to_string(index=False)
)

print("\nSMALL TEST PARTITIONS:")
small = (
    df[df["test_n_positive"] <= 2]
    [["benchmark", "graph_id"]]
    .drop_duplicates()
)

print(small.to_string(index=False))
print("Count:", len(small))

print("\nSaved:", out)
print("========== Q12D COMPLETED ==========")
