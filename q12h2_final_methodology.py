import ast
from pathlib import Path

path = Path("run_q12f_matched_baselines.py")
source = path.read_text(encoding="utf-8-sig")
lines = source.splitlines()
tree = ast.parse(source)

print("========== Q12H2 FINAL METHODOLOGY CHECK ==========")

functions = {}

for node in tree.body:
    if isinstance(node, ast.FunctionDef):
        functions[node.name] = node

for name in ["set_seed", "load_graph", "experiment"]:
    node = functions.get(name)

    if node is None:
        print(f"\nWARNING: {name} not found")
        continue

    print(f"\n{'=' * 65}")
    print(f"FUNCTION: {name}")
    print(f"LINES: {node.lineno}-{node.end_lineno}")
    print(f"{'=' * 65}")

    start = node.lineno
    end = node.end_lineno

    # Training was already inspected through line 392.
    if name == "experiment":
        start = max(start, 389)

    for line_no in range(start, end + 1):
        print(f"{line_no:04d}: {lines[line_no - 1]}")

print("\n========== TEST / VALIDATION REFERENCES ==========")

for i, line in enumerate(lines, start=1):
    lower = line.lower()

    if any(term in lower for term in [
        "tune_threshold(",
        "load_state_dict(",
        "best_epoch",
        "ix['test']",
        'ix["test"]',
        "compute_metrics(",
    ]):
        print(f"{i:04d}: {line}")

print("\n========== Q12H2 COMPLETED ==========")
