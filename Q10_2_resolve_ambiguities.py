from pathlib import Path
import csv
import sys
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    auc,
    confusion_matrix
)

root = Path(sys.argv[1])
results = root / "results"
audit_dir = results / "Q10_PR_AUC_AUDIT"

primary = results / "Q12F6_six_model_comparison" / "results_192.csv"
audit_file = audit_dir / "q10_all_runs_audit.csv"

def load(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def identity(r):
    return (
        r["benchmark"].strip(),
        r["graph_id"].strip(),
        r["variant"].strip(),
        int(r["seed"])
    )

def metric_match(a, b, tolerance=1e-6):
    return abs(float(a) - float(b)) <= tolerance

primary_rows = load(primary)
audit_rows = load(audit_file)

ambiguous = [
    r for r in audit_rows
    if r["status"] in ("AMBIGUOUS", "AMBIGUOUS_CAMPAIGN")
]

print("\n=== Q10.2 AMBIGUITY RESOLUTION ===")
print("Ambiguous runs:", len(ambiguous))

all_predictions = sorted(results.rglob("predictions.csv"))
diagnostics = []

for number, entry in enumerate(ambiguous, 1):

    target_key = identity(entry)

    matching_primary = [
        r for r in primary_rows
        if identity(r) == target_key
    ]

    print("\n" + "=" * 75)
    print("AMBIGUOUS RUN", number)
    print("Identity:", target_key)

    if len(matching_primary) != 1:
        print("WARNING: Primary identity is not unique")
        continue

    original = matching_primary[0]

    print("Expected campaign:", original.get("campaign", ""))
    print("Expected AP:", original["test_average_precision"])
    print("Expected AUROC:", original["test_auroc"])
    print("Expected edges:", original["test_n_edges"])
    print("Expected positives:", original["test_n_positive"])

    for path in all_predictions:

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

            if identity(first) != target_key:
                continue

            data = load(path)

            if any(identity(r) != target_key for r in data):
                print("Mixed identities:", path)
                continue

            test = [
                r for r in data
                if r["partition"].strip().lower() == "test"
            ]

            if not test:
                continue

            y = np.array(
                [int(r["y_true"]) for r in test]
            )

            probabilities = np.array(
                [float(r["probability"]) for r in test]
            )

            if (
                not np.isin(y, [0, 1]).all()
                or not np.isfinite(probabilities).all()
                or len(np.unique(y)) != 2
            ):
                continue

            ap = average_precision_score(y, probabilities)
            auroc = roc_auc_score(y, probabilities)

            precision, recall, _ = precision_recall_curve(
                y, probabilities
            )

            pr_auc = auc(recall, precision)

            matches = {
                "edges": len(y) == int(original["test_n_edges"]),
                "positives": int(y.sum()) == int(
                    original["test_n_positive"]
                ),
                "ap": metric_match(
                    ap, original["test_average_precision"]
                ),
                "auroc": metric_match(
                    auroc, original["test_auroc"]
                ),
            }

            threshold = float(original["test_threshold"])
            predictions = (probabilities >= threshold).astype(int)

            tn, fp, fn, tp = confusion_matrix(
                y, predictions, labels=[0, 1]
            ).ravel()

            for name, actual in (
                ("TP", tp), ("TN", tn),
                ("FP", fp), ("FN", fn)
            ):
                matches[name] = int(actual) == int(
                    original["test_" + name]
                )

            campaign = path.relative_to(results).parts[0]

            record = {
                "benchmark": target_key[0],
                "graph_id": target_key[1],
                "variant": target_key[2],
                "seed": target_key[3],
                "candidate_campaign": campaign,
                "expected_campaign": original.get("campaign", ""),
                "candidate_path": str(path),
                "n_edges": len(y),
                "n_positive": int(y.sum()),
                "ap": float(ap),
                "auroc": float(auroc),
                "pr_auc_trapezoidal": float(pr_auc),
                "n_matches": sum(matches.values()),
                "all_metrics_match": all(matches.values()),
            }

            diagnostics.append(record)

            print("\nCandidate:", campaign)
            print("File:", path)
            print("AP:", round(float(ap), 8))
            print("AUROC:", round(float(auroc), 8))
            print("PR-AUC:", round(float(pr_auc), 8))
            print("Checks:", matches)
            print("ALL MATCH:", all(matches.values()))

        except Exception as exc:
            print("Candidate error:", path, str(exc))

print("\n=== SUMMARY ===")

for entry in ambiguous:
    k = identity(entry)
    candidates = [
        r for r in diagnostics
        if (
            r["benchmark"],
            r["graph_id"],
            r["variant"],
            int(r["seed"])
        ) == k
    ]
    valid = [r for r in candidates if r["all_metrics_match"]]

    print(
        k,
        "| candidates:", len(candidates),
        "| metric-matched:", len(valid)
    )

if diagnostics:
    output = audit_dir / "q10_ambiguity_diagnostics.csv"
    with output.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(diagnostics[0].keys())
        )
        writer.writeheader()
        writer.writerows(diagnostics)

    print("\nSaved:", output)

print("\n=== Q10.2 COMPLETED ===")
print("No original data modified.")
print("No model training performed.")
