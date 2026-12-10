import ast
from pathlib import Path

path = Path("run_q9_ordered_mp.py")
source = path.read_text(encoding="utf-8-sig")
lines = source.splitlines()
tree = ast.parse(source)

print("========== Q12F ARCHITECTURE INSPECTION ==========")

for node in ast.walk(tree):
    if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
        name = node.name.lower()

        if any(x in name for x in [
            "quantum", "classical", "encoder",
            "message", "temporal", "model",
            "split", "train", "threshold",
            "predict"
        ]):
            print(
                f"{node.name}: "
                f"lines {node.lineno}-{node.end_lineno}"
            )

print("\n========== MODEL DEFINITIONS ==========")

for node in tree.body:
    if isinstance(node, ast.ClassDef):
        print(f"\nCLASS: {node.name}")

        for child in node.body:
            if isinstance(child, ast.FunctionDef):
                if child.name in ("__init__", "forward"):
                    start = child.lineno - 1
                    end = min(
                        child.end_lineno,
                        start + 75
                    )
                    print(
                        "\n".join(lines[start:end])
                    )

print("\n========== END ==========")
