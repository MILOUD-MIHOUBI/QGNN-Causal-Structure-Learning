from pathlib import Path
import csv
from collections import Counter

root = Path("datasets")
output = Path("results/Q11_dataset_inventory")
output.mkdir(parents=True, exist_ok=True)

rows = []

for benchmark in ["FMRI", "FinanceCPT"]:
    base = root / benchmark

    for path in sorted(base.rglob("*.csv")):
        relative = path.relative_to(base)

        rows.append({
            "benchmark": benchmark,
            "relative_path": str(relative),
            "filename": path.name,
            "parent_directory": str(relative.parent),
            "size_bytes": path.stat().st_size
        })

csv_path = output / "dataset_files.csv"

with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("========== Q11 DATASET INVENTORY ==========")
print("Total CSV files:", len(rows))

for benchmark in ["FMRI", "FinanceCPT"]:
    subset = [r for r in rows if r["benchmark"] == benchmark]

    print("\nBENCHMARK:", benchmark)
    print("CSV files:", len(subset))

    counts = Counter(r["parent_directory"] for r in subset)

    for folder, count in sorted(counts.items()):
        print(f"  {folder}: {count}")

print("\nSaved:", csv_path)
print("========== INVENTORY COMPLETE ==========")
