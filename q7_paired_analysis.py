import pandas as pd
from pathlib import Path

src = Path("results/Q5_consolidated/results_108.csv")
out = Path("results/Q7_paired_analysis")
out.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(src)

keys = ["benchmark", "graph_id", "seed"]
metrics = ["test_f1", "test_auroc",
           "test_average_precision"]

comparisons = [
    ("quantum", "classical"),
    ("quantum", "classical_matched"),
    ("quantum", "noent"),
    ("quantum", "shallow"),
    ("quantum", "linear_readout"),
]

assert len(df) == 108
assert not df.duplicated(keys + ["variant"]).any()

records = []

for a, b in comparisons:
    left = df[df.variant == a].set_index(keys)
    right = df[df.variant == b].set_index(keys)

    if set(left.index) != set(right.index):
        raise ValueError(f"Unpaired runs: {a} / {b}")

    for metric in metrics:
        pair = pd.DataFrame({
            "A": left[metric],
            "B": right[metric]
        }).dropna()

        pair["difference"] = pair["A"] - pair["B"]
        pair = pair.reset_index()

        by_graph = (
            pair.groupby(["benchmark", "graph_id"])
            ["difference"].mean().reset_index()
        )

        for benchmark, group in by_graph.groupby("benchmark"):
            d = group["difference"]
            records.append({
                "benchmark": benchmark,
                "comparison": f"{a} - {b}",
                "metric": metric,
                "n_graphs": len(d),
                "mean_difference": d.mean(),
                "median_difference": d.median(),
                "graphs_positive": int((d > 0).sum()),
                "graphs_negative": int((d < 0).sum()),
                "graphs_tied": int((d == 0).sum())
            })

result = pd.DataFrame(records)
result.to_csv(out / "paired_summary.csv", index=False)

print("\n===== Q7 PAIRED ANALYSIS =====")
for metric in metrics:
    print(f"\n===== {metric} =====")
    subset = result[result.metric == metric]
    print(subset.to_string(index=False, float_format="%.4f"))

print("\nRESULT SAVED:")
print(out / "paired_summary.csv")
