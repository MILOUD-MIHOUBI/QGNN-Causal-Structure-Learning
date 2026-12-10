from pathlib import Path
import ast

source = Path("q11e_full_prediction_audit.py")
target = Path("q12f5_six_model_audit.py")

code = source.read_text(encoding="utf-8-sig")

start = code.index("CAMPAIGNS = [")
end = code.index("\nOUTPUT =", start)

campaigns = '''CAMPAIGNS = [
    Path("results/Q10_pilot_2graphs_2seeds"),
    Path("results/Q11C_diverse_structures_pilot"),
    Path("results/Q11F_remaining_structures_batch1"),
    Path("results/Q11F_remaining_structures_batch2"),
    Path("results/Q12F_matched_full_16graphs"),
]
'''

code = code[:start] + campaigns + code[end:]

def replace_once(old, new, label):
    global code
    n = code.count(old)
    if n != 1:
        raise RuntimeError(
            f"{label}: expected 1 match, found {n}"
        )
    code = code.replace(old, new, 1)

replace_once(
    'Path("results/Q11E_prediction_audit")',
    'Path("results/Q12F5_six_model_audit")',
    "Output directory"
)

# Compare models across campaigns:
# remove campaign name from the comparison key.
replace_once(
    'comparison_key = (\n'
    '                campaign.name,\n',
    'comparison_key = (\n',
    "Cross-campaign grouping"
)

replace_once(
    "if len(variants) != 4:",
    "if len(variants) != 6:",
    "Six-model coverage"
)

replace_once(
    '"Expected 4 variants"',
    '"Expected 6 variants"',
    "Error label"
)

# Rename report headings.
code = code.replace(
    "Q11E FINAL REPORT",
    "Q12F5 SIX-MODEL FINAL REPORT"
)
code = code.replace(
    "PASS: Q11E prediction-level audit",
    "PASS: Q12F5 six-model audit"
)

ast.parse(code)
target.write_text(code, encoding="utf-8")

print("Created:", target)
print("Syntax: PASS")
