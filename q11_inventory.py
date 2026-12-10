from pathlib import Path
from collections import Counter

root = Path("datasets")

print("========== DATASET INVENTORY ==========")

for benchmark in ["FMRI", "FinanceCPT"]:
    directory = root / benchmark
    files = [p for p in directory.rglob("*") if p.is_file()]
    extensions = Counter(p.suffix.lower() for p in files)

    print(f"\n{benchmark}")
    print("Total physical files:", len(files))
    print("Extensions:", dict(extensions))

print("\n========== TOTAL ==========")
print("All physical files:",
      sum(1 for p in root.rglob("*") if p.is_file()))
