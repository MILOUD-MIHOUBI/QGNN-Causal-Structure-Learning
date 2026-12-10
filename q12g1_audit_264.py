from pathlib import Path
from collections import defaultdict, Counter
import csv
import math
import numpy as np
from sklearn.metrics import (
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

CAMPAIGNS = [
    Path("results/Q10_pilot_2graphs_2seeds"),
    Path("results/Q11C_diverse_structures_pilot"),
    Path("results/Q11F_remaining_structures_batch1"),
    Path("results/Q11F_remaining_structures_batch2"),
    Path("results/Q12F_matched_full_16graphs"),
    Path("results/Q12G_robustness_4graphs_3seeds"),
]

OUTPUT = Path("results/Q12G1_prediction_audit")
OUTPUT.mkdir(parents=True, exist_ok=True)

errors = []
warnings = []
records = []
groups = defaultdict(dict)

def add_error(*values):
    errors.append(" | ".join(map(str, values)))

def close(a, b, tol=1e-6):
    return math.isclose(
        float(a), float(b),
        rel_tol=tol,
        abs_tol=tol
    )

def load_csv(path):
    with path.open(
        newline="", encoding="utf-8-sig"
    ) as f:
        return list(csv.DictReader(f))

def edge_key(row):
    return (
        int(row["edge_index"]),
        int(row["source"]),
        int(row["target"]),
    )

for campaign in CAMPAIGNS:
    print("\nCAMPAIGN:", campaign.name)

    summaries = load_csv(campaign / "results.csv")
    summary_by_run = {
        (
            r["benchmark"],
            r["graph_id"],
            r["variant"],
            int(r["seed"]),
        ): r
        for r in summaries
    }

    files = sorted(campaign.rglob("predictions.csv"))
    print("Prediction files:", len(files))
    print("Summary rows:", len(summaries))

    if len(files) != len(summaries):
        add_error(
            campaign.name,
            "Number of prediction files differs from results"
        )

    seen_runs = set()

    for file in files:
        rows = load_csv(file)
        if not rows:
            add_error(file, "Empty predictions")
            continue

        first = rows[0]
        run_key = (
            first["benchmark"],
            first["graph_id"],
            first["variant"],
            int(first["seed"]),
        )

        if run_key in seen_runs:
            add_error(run_key, "Duplicate prediction run")
        seen_runs.add(run_key)

        summary = summary_by_run.get(run_key)
        if summary is None:
            add_error(run_key, "Missing results.csv entry")
            continue

        partition_edges = {}

        for part in ("train", "val", "test"):
            part_rows = [
                r for r in rows
                if r["partition"] == part
            ]

            keys = [edge_key(r) for r in part_rows]

            if len(keys) != len(set(keys)):
                add_error(run_key, part, "Duplicate edges")

            y = np.array([
                int(r["y_true"]) for r in part_rows
            ], dtype=int)

            prob = np.array([
                float(r["probability"])
                for r in part_rows
            ], dtype=float)

            pred = np.array([
                int(r["predicted_label"])
                for r in part_rows
            ], dtype=int)

            thresholds = np.array([
                float(r["threshold"])
                for r in part_rows
            ], dtype=float)

            if len(y) == 0:
                add_error(run_key, part, "Empty partition")
                continue

            if not np.isin(y, [0, 1]).all():
                add_error(run_key, part, "Invalid labels")
                continue

            if not np.isin(pred, [0, 1]).all():
                add_error(run_key, part, "Invalid predictions")
                continue

            if not np.isfinite(prob).all():
                add_error(run_key, part, "Nonfinite probability")
                continue

            if (prob < 0).any() or (prob > 1).any():
                add_error(run_key, part, "Invalid probability range")

            if not np.isfinite(thresholds).all():
                add_error(run_key, part, "Nonfinite threshold")
                continue

            if not np.allclose(
                thresholds, float(summary["threshold"]),
                atol=1e-8, rtol=0
            ):
                add_error(run_key, part, "Threshold mismatch")

            near_threshold = np.isclose(
                prob, thresholds, atol=1e-7, rtol=0
            )

            predicted_from_threshold = (
                prob >= thresholds
            ).astype(int)

            mismatches = (
                predicted_from_threshold != pred
            ) & ~near_threshold

            if mismatches.any():
                add_error(
                    run_key, part,
                    "Predicted-label/threshold mismatch",
                    int(mismatches.sum())
                )

            tn, fp, fn, tp = confusion_matrix(
                y, pred, labels=[0, 1]
            ).ravel()

            f1 = f1_score(y, pred, zero_division=0)

            if len(np.unique(y)) == 2:
                auroc = roc_auc_score(y, prob)
                ap = average_precision_score(y, prob)
            else:
                auroc = float("nan")
                ap = float("nan")
                warnings.append(
                    f"{run_key} | {part} | single class"
                )

            metrics = {
                "TP": tp, "TN": tn,
                "FP": fp, "FN": fn,
                "n_edges": len(y),
                "n_positive": int(y.sum()),
                "f1": f1,
                "auroc": auroc,
                "average_precision": ap,
            }

            for metric, computed in metrics.items():
                field = f"{part}_{metric}"
                reported = float(summary[field])

                if np.isnan(computed):
                    continue

                if not close(computed, reported):
                    add_error(
                        run_key, part, metric,
                        "computed", computed,
                        "reported", reported
                    )

            if part == "test" and y.sum() <= 2:
                warnings.append(
                    f"{run_key} | test | "
                    f"only {int(y.sum())} positive edge(s)"
                )

            if (
                part == "test"
                and np.isfinite(ap)
                and ap > 0.95
                and f1 < 0.5
            ):
                warnings.append(
                    f"{run_key} | test | "
                    f"high AP={ap:.4f}, low F1={f1:.4f}"
                )

            partition_edges[part] = set(keys)

            comparison_key = (
                first["benchmark"],
                first["graph_id"],
                int(first["seed"]),
                part,
            )

            groups[comparison_key][first["variant"]] = {
                edge_key(r): int(r["y_true"])
                for r in part_rows
            }

            records.append({
                "campaign": campaign.name,
                "benchmark": first["benchmark"],
                "graph_id": first["graph_id"],
                "variant": first["variant"],
                "seed": int(first["seed"]),
                "partition": part,
                "n_edges": len(y),
                "n_positive": int(y.sum()),
                "f1_recomputed": f1,
                "ap_recomputed": ap,
                "auroc_recomputed": auroc,
            })

        if len(partition_edges) == 3:
            for a, b in (
                ("train", "val"),
                ("train", "test"),
                ("val", "test"),
            ):
                overlap = partition_edges[a] & partition_edges[b]
                if overlap:
                    add_error(
                        run_key, "Partition overlap",
                        a, b, len(overlap)
                    )

    if len(seen_runs) != len(summary_by_run):
        add_error(
            campaign.name,
            "Missing or duplicate result coverage"
        )

print("\n========== CROSS-MODEL EDGE AUDIT ==========")

matched_groups = 0

for key, variants in groups.items():
    if len(variants) != 6:
        add_error(key, "Expected 6 variants", len(variants))
        continue

    mappings = list(variants.values())
    reference = mappings[0]

    if all(m == reference for m in mappings[1:]):
        matched_groups += 1
    else:
        add_error(key, "Different edges or labels")

with (OUTPUT / "recomputed_metrics.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=records[0].keys()
    )
    writer.writeheader()
    writer.writerows(records)

with (OUTPUT / "errors.txt").open(
    "w", encoding="utf-8"
) as f:
    f.write("\n".join(errors))

with (OUTPUT / "warnings.txt").open(
    "w", encoding="utf-8"
) as f:
    f.write("\n".join(warnings))

print("\n========== Q12G1 FINAL AUDIT REPORT ==========")
print("Prediction partitions audited:", len(records))
print("Cross-model groups:", len(groups))
print("Exactly matched groups:", matched_groups)
print("Errors:", len(errors))
print("Warnings:", len(warnings))

print("\nERROR DETAILS:")
for e in errors[:20]:
    print(e)

print("\nWARNING TYPES:")
for name, count in Counter(
    "few positives" if "positive edge" in w
    else "high AP / low F1" if "high AP=" in w
    else "single class"
    for w in warnings
).items():
    print(name, count)

print("\nSaved reports:", OUTPUT)

if errors:
    print("\nFAIL: Q11E audit detected inconsistencies")
else:
    print("\nPASS: Q12G1 prediction audit")

print("========== END ==========")
