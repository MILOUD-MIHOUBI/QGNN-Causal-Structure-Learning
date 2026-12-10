from pathlib import Path
import csv

folders = [
    Path("results/Q10_pilot_2graphs_2seeds"),
    Path("results/Q11C_diverse_structures_pilot")
]

print("========== Q11E PREDICTION INSPECTION ==========")

for folder in folders:
    files = sorted(folder.rglob("predictions.csv"))
    print("\nCAMPAIGN:", folder.name)
    print("Prediction files:", len(files))

    if not files:
        continue

    sample = files[0]
    print("Sample file:", sample)

    with sample.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)

        print("\nCOLUMNS:")
        for col in reader.fieldnames or []:
            print(" ", col)

        print("\nFIRST THREE ROWS:")
        for i, row in enumerate(reader):
            if i >= 3:
                break
            print(row)

print("\n========== INSPECTION COMPLETE ==========")
