from pathlib import Path
from collections import defaultdict, Counter
import csv
import sys
import numpy as np
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
    auc,
    confusion_matrix
)

root = Path(sys.argv[1])
results = root / "results"
out = results / "Q10_PR_AUC_AUDIT"
out.mkdir(parents=True, exist_ok=True)

primary = results / "Q12F6_six_model_comparison" / "results_192.csv"
audit = out / "q10_all_runs_audit.csv"
q10_runs = results / "Q10_pilot_2graphs_2seeds" / "runs"

print("\n=== Q10.3 FINAL CONSOLIDATION ===")

def read(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write(name, rows):
    if not rows:
        return
    path = out / name
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("Saved:", path)

def identity(r):
    return (
        r["benchmark"].strip(),
        r["graph_id"].strip(),
        r["variant"].strip(),
        int(r["seed"])
    )

if not primary.is_file() or not audit.is_file():
    raise SystemExit("Q12 results or Q10.1 audit missing")

original = read(primary)
audited = read(audit)

audit_map = {identity(r): r for r in audited}

if len(original) != 192 or len(audit_map) != 192:
    raise SystemExit("Unexpected number of original or audited runs")

if len(set(identity(r) for r in original)) != 192:
    raise SystemExit("Duplicate run identities")

final = []
errors = []
edge_groups = defaultdict(list)

for row in original:
    k = identity(row)

    try:
        entry = audit_map[k]

        if entry["status"] == "VALID":
            path = Path(entry["prediction_file"])

        elif entry["status"] in ("AMBIGUOUS", "AMBIGUOUS_CAMPAIGN"):
            if row.get("campaign", "").strip() != "Q10":
                raise ValueError("Unexpected ambiguous campaign")

            candidates = []
            for p in q10_runs.rglob("predictions.csv"):
                data = read(p)
                if data and all(identity(x) == k for x in data):
                    candidates.append(p)

            if len(candidates) != 1:
                raise ValueError(
                    f"Expected one Q10 candidate, got {len(candidates)}"
                )

            path = candidates[0]

        else:
            raise ValueError("Unvalidated run")

        data = read(path)

        if not data or any(identity(x) != k for x in data):
            raise ValueError("Run identity mismatch")

        test = [
            x for x in data
            if x["partition"].strip().lower() == "test"
        ]

        if not test:
            raise ValueError("No test predictions")

        y = np.array([int(x["y_true"]) for x in test])
        scores = np.array([float(x["probability"]) for x in test])

        if not np.isin(y, [0, 1]).all():
            raise ValueError("Invalid binary labels")

        if not np.isfinite(scores).all():
            raise ValueError("Non-finite prediction scores")

        if not np.all((scores >= 0) & (scores <= 1)):
            raise ValueError("Invalid probability range")

        if len(np.unique(y)) != 2:
            raise ValueError("Single-class test set")

        edges = [
            (int(x["source"]), int(x["target"]), int(x["y_true"]))
            for x in test
        ]

        if len(set((s, t) for s, t, _ in edges)) != len(edges):
            raise ValueError("Duplicate directed test edges")

        if len(y) != int(row["test_n_edges"]):
            raise ValueError("Test edge count mismatch")

        if int(y.sum()) != int(row["test_n_positive"]):
            raise ValueError("Test positive count mismatch")

        ap = float(average_precision_score(y, scores))
        roc = float(roc_auc_score(y, scores))

        precision, recall, _ = precision_recall_curve(y, scores)
        pr_auc = float(auc(recall, precision))

        threshold = float(row["test_threshold"])
        predicted = (scores >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y, predicted, labels=[0, 1]
        ).ravel()

        checks = [
            abs(ap - float(row["test_average_precision"])) <= 1e-6,
            abs(roc - float(row["test_auroc"])) <= 1e-6,
            int(tp) == int(row["test_TP"]),
            int(tn) == int(row["test_TN"]),
            int(fp) == int(row["test_FP"]),
            int(fn) == int(row["test_FN"])
        ]

        if not all(checks):
            raise ValueError("Stored metrics mismatch")

        final.append({
            "benchmark": k[0],
            "graph_id": k[1],
            "variant": k[2],
            "seed": k[3],
            "campaign": row.get("campaign", ""),
            "test_n_edges": len(y),
            "test_n_positive": int(y.sum()),
            "test_prevalence": float(y.mean()),
            "test_auroc": roc,
            "test_average_precision": ap,
            "test_pr_auc_trapezoidal": pr_auc,
            "prediction_file": str(path),
            "status": "VALID"
        })

        edge_groups[(k[0], k[1], k[3])].append({
            "variant": k[2],
            "edges": set(edges)
        })

    except Exception as exc:
        errors.append({
            "identity": str(k),
            "error": str(exc)
        })

print("\n=== CONSOLIDATION STATUS ===")
print("Validated:", len(final))
print("Problems:", len(errors))

write("q10_3_problems.csv", errors)

if len(final) != 192 or errors:
    print("STOP: incomplete consolidation")
    sys.exit(1)

write("q10_pr_auc_final_192.csv", final)

print("\n=== MODEL COUNTS ===")
for name, count in sorted(Counter(
    (r["benchmark"], r["variant"]) for r in final
).items()):
    print(name, count)

print("\n=== EXACT EDGE COMPARABILITY ===")

paired = []

for (benchmark, graph, seed), items in sorted(edge_groups.items()):
    variants = [x["variant"] for x in items]
    reference_edges = items[0]["edges"]

    same_edges = all(
        x["edges"] == reference_edges for x in items
    )

    complete = (
        len(items) == 6
        and len(set(variants)) == 6
        and same_edges
    )

    paired.append({
        "benchmark": benchmark,
        "graph_id": graph,
        "seed": seed,
        "n_models": len(items),
        "same_exact_test_edges": same_edges,
        "complete_six_models": complete
    })

write("q10_exact_edge_audit.csv", paired)
write("q10_paired_audit.csv", paired)

print("Graph-seed groups:", len(paired))
print("Complete paired groups:", sum(
    r["complete_six_models"] for r in paired
))
print("Groups with different test edges:", sum(
    not r["same_exact_test_edges"] for r in paired
))

print("\n=== FINAL PR-AUC SUMMARY ===")

summary = []

for benchmark, variant in sorted(set(
    (r["benchmark"], r["variant"]) for r in final
)):
    selected = [
        r for r in final
        if r["benchmark"] == benchmark
        and r["variant"] == variant
    ]

    values = np.array([
        r["test_pr_auc_trapezoidal"] for r in selected
    ])

    summary.append({
        "benchmark": benchmark,
        "variant": variant,
        "n_runs": len(values),
        "mean_pr_auc": float(np.mean(values)),
        "std_pr_auc": float(np.std(values, ddof=1)),
        "median_pr_auc": float(np.median(values)),
        "min_pr_auc": float(np.min(values)),
        "max_pr_auc": float(np.max(values))
    })

write("q10_pr_auc_final_summary.csv", summary)

for row in summary:
    print(row)

print("\n=== Q10.3 FINISHED ===")
print("No training performed.")
print("Original results unchanged.")
