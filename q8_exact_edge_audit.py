from pathlib import Path
import pandas as pd

folders = [
    "stage_Q3_multigraph_3seeds",
    "stage_Q4_extended_structures",
    "stage_Q4_seed33",
]

records = []

for folder in folders:
    root = Path("results") / folder / "runs"

    for run_dir in root.iterdir():
        if not run_dir.is_dir():
            continue

        file = run_dir / "predictions.csv"
        if not file.exists():
            raise RuntimeError(f"Missing predictions: {run_dir}")

        df = pd.read_csv(file)

        required = [
            "benchmark", "graph_id", "seed",
            "variant", "partition", "edge_index", "y_true"
        ]

        if not set(required).issubset(df.columns):
            raise RuntimeError(f"Missing columns: {file}")

        records.append(df[required])

pred = pd.concat(records, ignore_index=True)

keys = ["benchmark", "graph_id", "seed", "partition"]
errors = []

for name, group in pred.groupby(keys):
    signatures = []

    for variant, part in group.groupby("variant"):
        if part["edge_index"].duplicated().any():
            errors.append((name, variant, "duplicate edge"))
            continue

        signature = tuple(
            zip(
                part.sort_values("edge_index")["edge_index"].astype(int),
                part.sort_values("edge_index")["y_true"].astype(int)
            )
        )

        signatures.append((variant, signature))

    if len(signatures) != 6:
        errors.append((name, "missing variants"))
    elif len({sig for _, sig in signatures}) != 1:
        errors.append((name, "different edges or labels"))

print("========== Q8 EXACT EDGE AUDIT ==========")
print("Prediction rows:", len(pred))
print("Graph/seed/partition groups:", pred.groupby(keys).ngroups)
print("Inconsistencies:", len(errors))

for error in errors[:20]:
    print("ERROR:", error)

if errors:
    raise SystemExit(1)

print("PASS: exact edge indices and labels match across variants.")
