from pathlib import Path
from collections import defaultdict, Counter
import csv
import math
import sys

import numpy as np
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    auc,
)

root = Path(sys.argv[1])
results = root / "results"
primary = results / "Q12F6_six_model_comparison" / "results_192.csv"
out = results / "Q10_PR_AUC_AUDIT"
out.mkdir(parents=True, exist_ok=True)

print("=== Q10.1: PR-AUC RECONSTRUCTION AUDIT ===")

if not primary.is_file():
    raise SystemExit(f"Primary results missing: {primary}")

def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def save_csv(name, rows):
    if not rows:
        return
    path = out / name
    fields = list(dict.fromkeys(
        k for row in rows for k in row.keys()
    ))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("Saved:", path)

def key(row):
    return (
        str(row["benchmark"]).strip(),
        str(row["graph_id"]).strip(),
        str(row["variant"]).strip(),
        int(row["seed"]),
    )

primary_rows = read_csv(primary)
print("Primary Q12 rows:", len(primary_rows))

if len(primary_rows) != 192:
    print("WARNING: Expected 192 Q12 rows")

pred_files = sorted(results.rglob("predictions.csv"))
print("Prediction files found:", len(pred_files))

index = defaultdict(list)
invalid_files = []

for path in pred_files:
    try:
        with path.open(
            "r", encoding="utf-8-sig", newline=""
        ) as f:
            reader = csv.DictReader(f)
            first = next(reader, None)
        if first is None:
            continue

        if not all(k in first for k in
                   ("benchmark", "graph_id", "variant", "seed")):
            continue

        campaign = path.relative_to(results).parts[0]
        index[key(first)].append((campaign, path))
    except Exception as exc:
        invalid_files.append({
            "path": str(path),
            "error": str(exc)
        })

audit = []
metrics = []

for row in primary_rows:
    result = {
        "benchmark": row["benchmark"],
        "graph_id": row["graph_id"],
        "variant": row["variant"],
        "seed": row["seed"],
        "campaign": row.get("campaign", ""),
    }

    matches = index.get(key(row), [])
    result["n_candidates"] = len(matches)

    if not matches:
        result["status"] = "MISSING"
        audit.append(result)
        continue

    campaign = str(row.get("campaign", "")).strip()

    if campaign:
        exact = [
            item for item in matches
            if item[0] == campaign
        ]
    else:
        exact = []

    if len(exact) == 1:
        selected = exact[0]
        selection = "EXACT_CAMPAIGN"
    elif len(exact) > 1:
        result["status"] = "AMBIGUOUS_CAMPAIGN"
        audit.append(result)
        continue
    elif len(matches) == 1:
        selected = matches[0]
        selection = "UNIQUE_KEY"
    else:
        result["status"] = "AMBIGUOUS"
        result["candidate_campaigns"] = ";".join(
            sorted(set(c for c, _ in matches))
        )
        audit.append(result)
        continue

    selected_campaign, path = selected
    result["prediction_file"] = str(path)
    result["selection"] = selection
    result["prediction_campaign"] = selected_campaign

    try:
        predictions = read_csv(path)

        required = {
            "partition", "y_true", "probability",
            "edge_index", "source", "target"
        }

        if not predictions or not required.issubset(
            predictions[0].keys()
        ):
            raise ValueError("Missing prediction columns")

        if any(key(p) != key(row) for p in predictions):
            raise ValueError("Inconsistent run identity")

        test = [
            p for p in predictions
            if p["partition"].strip().lower() == "test"
        ]

        if not test:
            raise ValueError("No test predictions")

        edges = [
            (p["edge_index"], p["source"], p["target"])
            for p in test
        ]

        if len(edges) != len(set(edges)):
            raise ValueError("Duplicate test edges")

        y = np.array(
            [int(p["y_true"]) for p in test],
            dtype=int
        )
        scores = np.array(
            [float(p["probability"]) for p in test],
            dtype=float
        )

        if not np.isin(y, [0, 1]).all():
            raise ValueError("Non-binary labels")

        if not np.isfinite(scores).all():
            raise ValueError("Non-finite probabilities")

        if np.any((scores < 0) | (scores > 1)):
            raise ValueError("Probabilities outside [0,1]")

        if len(np.unique(y)) < 2:
            raise ValueError("Single-class test partition")

        expected_n = int(row["test_n_edges"])
        expected_pos = int(row["test_n_positive"])

        if len(y) != expected_n:
            raise ValueError("Test edge count mismatch")

        if int(y.sum()) != expected_pos:
            raise ValueError("Positive count mismatch")

        precision, recall, _ = precision_recall_curve(
            y, scores
        )

        pr_auc = float(auc(recall, precision))
        ap = float(average_precision_score(y, scores))
        stored_ap = float(row["test_average_precision"])
        difference = abs(ap - stored_ap)

        result.update({
            "test_edges": len(y),
            "test_positives": int(y.sum()),
            "pr_auc_trapezoidal": pr_auc,
            "ap_recomputed": ap,
            "ap_original": stored_ap,
            "ap_difference": difference,
        })

        if not math.isfinite(stored_ap):
            result["status"] = "INVALID_STORED_AP"
        elif difference > 1e-6:
            result["status"] = "AP_MISMATCH"
        else:
            result["status"] = "VALID"
            metrics.append(result.copy())

    except Exception as exc:
        result["status"] = "INVALID"
        result["error"] = str(exc)

    audit.append(result)

save_csv("q10_all_runs_audit.csv", audit)
save_csv("q10_valid_pr_auc.csv", metrics)
save_csv("q10_invalid_prediction_files.csv", invalid_files)

print("\n=== AUDIT STATUS ===")
for name, count in sorted(Counter(
    r["status"] for r in audit
).items()):
    print(f"{name}: {count}")

print("\nValidated runs:", len(metrics), "/", len(primary_rows))

if metrics:
    print("\n=== VALIDATED METRICS BY BENCHMARK / MODEL ===")
    grouped = defaultdict(list)

    for r in metrics:
        grouped[(r["benchmark"], r["variant"])].append(
            r["pr_auc_trapezoidal"]
        )

    summary = []
    for (benchmark, variant), values in sorted(grouped.items()):
        summary.append({
            "benchmark": benchmark,
            "variant": variant,
            "n_runs": len(values),
            "mean_pr_auc": float(np.mean(values)),
            "std_pr_auc": (
                float(np.std(values, ddof=1))
                if len(values) > 1 else ""
            ),
        })

    save_csv("q10_preliminary_summary.csv", summary)
    for s in summary:
        print(s)

print("\n=== AUDIT FINISHED: NO TRAINING ===")
print("Outputs:", out)
