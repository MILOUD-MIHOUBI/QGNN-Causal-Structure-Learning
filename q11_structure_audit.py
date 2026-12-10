from pathlib import Path
from collections import defaultdict
import hashlib
import csv
import numpy as np
import run_q9_ordered_mp as q9

items = q9.get_dataset_items(Path("datasets"))
groups = defaultdict(list)
rows = []

for item in items:
    adj = q9.read_numeric_matrix(item["adjacency"])
    adj = np.asarray(adj)

    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        raise ValueError(
            f'Invalid adjacency for {item["id"]}: {adj.shape}'
        )

    if not np.isin(adj, [0, 1]).all():
        raise ValueError(
            f'Non-binary adjacency for {item["id"]}'
        )

    canonical = np.ascontiguousarray(
        adj.astype(np.uint8)
    )

    payload = (
        str(canonical.shape).encode()
        + canonical.tobytes()
    )

    signature = hashlib.sha256(payload).hexdigest()
    key = (item["benchmark"], signature)

    groups[key].append(item["id"])

    rows.append({
        "benchmark": item["benchmark"],
        "graph_id": item["id"],
        "n_nodes": adj.shape[0],
        "n_edges": int(np.count_nonzero(adj)),
        "structure_sha256": signature
    })

output = Path("results/Q11_dataset_inventory")
output.mkdir(parents=True, exist_ok=True)

with (output / "adjacency_structures.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("========== Q11 STRUCTURE AUDIT ==========")

for benchmark in ["fMRI", "FinanceCPT"]:
    selected = [
        (key, ids)
        for key, ids in groups.items()
        if key[0] == benchmark
    ]

    print(f"\n{benchmark}")
    print("Graphs:", sum(len(ids) for _, ids in selected))
    print("Distinct adjacency structures:", len(selected))

    for i, (key, ids) in enumerate(selected, 1):
        print(f"  Structure {i}: {len(ids)} graph(s)")
        print("   ", ", ".join(ids))

print("\nSaved:",
      output / "adjacency_structures.csv")
print("========== AUDIT COMPLETE ==========")
