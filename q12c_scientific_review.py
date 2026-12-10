import pandas as pd
from pathlib import Path

paired = pd.read_csv(
    "results/Q12_paired_analysis/paired_summary.csv"
)

results = pd.read_csv(
    "results/Q12_consolidated/results_128.csv"
)

print("========== Q12C SCIENTIFIC REVIEW ==========")

for metric in [
    "test_f1",
    "test_average_precision",
    "test_auroc"
]:
    print("\nMETRIC:", metric)

    selected = paired[
        paired["metric"] == metric
    ]

    print(
        selected[[
            "benchmark",
            "comparison",
            "mean_delta",
            "ci95_low",
            "ci95_high",
            "wins",
            "ties",
            "losses"
        ]].round(4).to_string(index=False)
    )

print("\n========== MODEL CAPACITY ==========")

print(
    results.groupby("variant")[
        [
            "encoder_params",
            "edge_predictor_params",
            "total_params",
            "training_seconds",
            "inference_seconds",
        ]
    ].agg(["mean", "min", "max"]).round(3).to_string()
)

print("\n========== GRAPH SIZE ==========")

print(
    results.groupby(
        ["benchmark", "graph_id"]
    )[["n_vars", "test_n_positive", "test_n_edges"]]
    .first()
    .to_string()
)

print("\n========== COMPLETED ==========")
