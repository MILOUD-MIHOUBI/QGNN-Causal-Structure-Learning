from pathlib import Path
import ast

src = Path("q12f5_six_model_audit.py")
dst = Path("q12g1_audit_264.py")

code = src.read_text(encoding="utf-8-sig")

old_campaign = (
    '    Path("results/Q12F_matched_full_16graphs"),'
)

new_campaign = (
    old_campaign + '\n'
    '    Path("results/Q12G_robustness_4graphs_3seeds"),'
)

if code.count(old_campaign) != 1:
    raise RuntimeError(
        "Could not locate original campaign list"
    )

code = code.replace(
    old_campaign,
    new_campaign,
    1
)

old_output = (
    'Path("results/Q12F5_six_model_audit")'
)

new_output = (
    'Path("results/Q12G1_prediction_audit")'
)

if code.count(old_output) != 1:
    raise RuntimeError(
        "Could not locate original output directory"
    )

code = code.replace(
    old_output,
    new_output,
    1
)

code = code.replace(
    "Q12F5 SIX-MODEL FINAL REPORT",
    "Q12G1 FINAL AUDIT REPORT"
)

code = code.replace(
    "PASS: Q12F5 six-model audit",
    "PASS: Q12G1 prediction audit"
)

ast.parse(code)

dst.write_text(
    code,
    encoding="utf-8"
)

print("========== Q12G1 PREPARATION ==========")
print("Created:", dst)
print("Original audit preserved:", src)
print("Syntax: PASS")
