from pathlib import Path

path = Path("run_q9_ordered_mp.py")
lines = path.read_text(
    encoding="utf-8-sig"
).splitlines()

terms = [
    "q9_quantum_mp",
    "q9_classical_mp",
    "argparse",
    "add_argument",
    "TemporalQGNN(",
    "def run_",
    "def main(",
    "if __name__",
]

matches = set()

for i, line in enumerate(lines):
    if any(term in line for term in terms):
        matches.add(i)

selected = set()

for i in matches:
    for j in range(
        max(0, i - 4),
        min(len(lines), i + 9)
    ):
        selected.add(j)

print("========== Q12F.2 INTEGRATION POINTS ==========")

previous = -2

for i in sorted(selected):
    if i > previous + 1:
        print("\n" + "-" * 60)

    print(f"{i + 1:04d}: {lines[i]}")
    previous = i

print("\n========== END ==========")
