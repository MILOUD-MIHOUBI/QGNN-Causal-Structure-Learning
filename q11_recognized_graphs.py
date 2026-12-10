from pathlib import Path
from collections import Counter
import run_q9_ordered_mp as q9

root = Path("datasets")
items = q9.get_dataset_items(root)

print("========== Q11 RECOGNIZED GRAPHS ==========")
print("Total graphs:", len(items))

counts = Counter(x["benchmark"] for x in items)

for benchmark, count in sorted(counts.items()):
    print(f"{benchmark}: {count}")

print("\n========== GRAPH IDS ==========")

for item in items:
    print(f'{item["benchmark"]:12s} | {item["id"]}')

print("\n========== END ==========")
