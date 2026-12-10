import ast
from pathlib import Path

path = Path("run_q12f_matched_baselines.py")
lines = path.read_text(
    encoding="utf-8-sig"
).splitlines()

tree = ast.parse("\n".join(lines))

print("========== Q12H1 METHODOLOGY AUDIT ==========")

keywords = [
    "split",
    "threshold",
    "train",
    "run",
    "metric",
    "seed",
    "evaluate",
]

selected = []

for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        name = node.name.lower()

        if any(k in name for k in keywords):
            selected.append(node)

print("\nMETHOD FUNCTIONS:")
for node in selected:
    print(
        f"{node.name}: "
        f"lines {node.lineno}-{node.end_lineno}"
    )

print("\n========== DATA SPLITTING ==========")
for node in selected:
    if "split" in node.name.lower():
        print(f"\n--- {node.name} ---")
        print("\n".join(
            lines[node.lineno-1:node.end_lineno]
        ))

print("\n========== THRESHOLD SELECTION ==========")
for node in selected:
    if "threshold" in node.name.lower():
        print(f"\n--- {node.name} ---")
        print("\n".join(
            lines[node.lineno-1:node.end_lineno]
        ))

print("\n========== TRAINING AND EVALUATION ==========")
# Show the core training region from the validated Q9 layout.
start = 315
end = 392

for number in range(start, min(end, len(lines)) + 1):
    print(f"{number:04d}: {lines[number-1]}")

print("\n========== END ==========")
