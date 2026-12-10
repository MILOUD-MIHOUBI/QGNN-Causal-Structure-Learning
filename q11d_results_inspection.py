import csv
from pathlib import Path

path = Path("results/Q11C_diverse_structures_pilot/results.csv")

with path.open(newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    rows = list(reader)

print("========== Q11C RESULTS AUDIT ==========")
print("Total runs:", len(rows))
print("\nAVAILABLE COLUMNS:")
for col in reader.fieldnames:
    print(" ", col)

print("\n========== SAMPLE RESULT ==========")
if rows:
    for key, value in rows[0].items():
        print(f"{key}: {value}")

print("\n========== COMPLETED ==========")
