import csv
import math
from pathlib import Path
from collections import defaultdict, Counter

source = Path(
    "results/Q11C_diverse_structures_pilot/results.csv"
)

with source.open(newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

print("========== Q11D METRIC AUDIT ==========")
print("Total runs:", len(rows))

errors = []
warnings = []
groups = defaultdict(list)
variants = set()

for r in rows:
    key = (
        r["benchmark"],
        r["graph_id"],
        int(r["seed"])
    )
    groups[key].append(r)
    variants.add(r["variant"])

    for part in ("train", "val", "test"):
        tp = int(r[f"{part}_TP"])
        tn = int(r[f"{part}_TN"])
        fp = int(r[f"{part}_FP"])
        fn = int(r[f"{part}_FN"])

        n = int(r[f"{part}_n_edges"])
        positives = int(r[f"{part}_n_positive"])
        reported_f1 = float(r[f"{part}_f1"])

        actual_n = tp + tn + fp + fn
        actual_pos = tp + fn

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        actual_f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        if actual_n != n:
            errors.append((key, r["variant"], part, "n_edges"))

        if actual_pos != positives:
            errors.append((key, r["variant"], part, "n_positive"))

        if not math.isclose(
            actual_f1, reported_f1, abs_tol=1e-7
        ):
            errors.append((key, r["variant"], part, "F1"))

        ap = float(r[f"{part}_average_precision"])

        if part == "test" and ap > 0.95 and actual_f1 < 0.5:
            warnings.append((
                key, r["variant"],
                "High AP / low F1",
                round(ap, 4),
                round(actual_f1, 4)
            ))

        if part == "test" and positives <= 2:
            warnings.append((
                key, r["variant"],
                "Very few test positives",
                positives
            ))

        global_threshold = float(r["threshold"])
        partition_threshold = float(r[f"{part}_threshold"])

        if not math.isclose(
            global_threshold, partition_threshold, abs_tol=1e-9
        ):
            errors.append((
                key, r["variant"], part, "threshold mismatch"
            ))

for key, rs in groups.items():
    if len(rs) != 4:
        errors.append((key, "Expected 4 variants"))

    signatures = {
        tuple(
            (
                int(r[f"{p}_n_edges"]),
                int(r[f"{p}_n_positive"])
            )
            for p in ("train", "val", "test")
        )
        for r in rs
    }

    if len(signatures) != 1:
        errors.append((key, "Different partition counts"))

print("\nDistinct variants:", len(variants))
print("Graph/seed groups:", len(groups))
print("Errors:", len(errors))
print("Warnings:", len(warnings))

print("\n========== ERRORS ==========")
for item in errors[:30]:
    print(item)

print("\n========== WARNINGS ==========")
counts = Counter(str(x[2]) for x in warnings)
for name, count in counts.items():
    print(name, ":", count)

for item in warnings[:20]:
    print(item)

print("\n========== RESULT ==========")
if errors:
    print("FAIL: inconsistencies detected")
else:
    print("PASS: aggregate metric checks")

print(
    "NOTE: exact edge identity and score-level AP/AUROC "
    "require prediction files."
)
