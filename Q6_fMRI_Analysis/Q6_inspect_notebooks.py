#!/usr/bin/env python3
"""Read-only inventory of QGNN Jupyter notebooks and their stored outputs.

Finds evidence of original 28-file fMRI scores, original 70-epoch protocol,
and reported weighted/unweighted F1. Does not assert that Q12 is original.

Use from Q6_fMRI_Analysis:
    python Q6_inspect_notebooks.py
"""
from __future__ import annotations
import csv
import json
from pathlib import Path
import re
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "Q6_notebook_evidence.txt"

NOTEBOOKS = [
    "01_QGNN_Experiments.ipynb",
    "01_QGNN_Experiments_Clean.ipynb",
    "01_QGNN_Experiments-Copy1.ipynb",
    "02_Results.ipynb",
    "12112026.ipynb",
]
PATTERNS = [
    ("historical_F1_097", re.compile(r"(?<!\d)0[.,]97\d*(?!\d)")),
    ("historical_F1_062", re.compile(r"(?<!\d)0[.,]62\d*(?!\d)")),
    ("weighted", re.compile(r"\b(?:unweighted|weighted|macro.?averag|micro.?averag|average\s*\(|np\.average)\b", re.I)),
    ("fMRI_timeseries", re.compile(r"(?:fMRI[/\\_ -]*timeseries|timeseries\d+\.(?:csv|txt))", re.I)),
    ("fMRI_graph_sizes", re.compile(r"(?:graph.?size|n_nodes|num_nodes|5.{0,15}10.{0,15}15.{0,15}50)", re.I)),
    ("per_file_metrics", re.compile(r"(?:per.?file|file.?level|f1_score|test_f1|classification_report|precision_recall_fscore_support)", re.I)),
    ("original_70_epochs", re.compile(r"(?:EPOCHS\s*[=:]\s*70\b|epochs\s*=\s*70\b|70\s*epochs)", re.I)),
]


def as_text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(str(v) for v in value if isinstance(v, str))
    return ""


def output_text(cell):
    arr = []
    for out in cell.get("outputs", []):
        if not isinstance(out, dict):
            continue
        txt = as_text(out.get("text"))
        if txt:
            arr.append(txt)
        data = out.get("data", {})
        if isinstance(data, dict):
            textplain = as_text(data.get("text/plain"))
            if textplain:
                arr.append(textplain)
    return "\n".join(arr)


def evidence(text, max_hits=12):
    out = []
    for label, pattern in PATTERNS:
        for match in list(pattern.finditer(text))[:max_hits]:
            start = max(0, match.start() - 100)
            end = min(len(text), match.end() + 150)
            context = text[start:end].replace("\r", " ").replace("\n", " ")
            context = re.sub(r"\s+", " ", context)
            out.append((label, context))
    return out


def scan():
    log = [
        "READ-ONLY AUDIT: Q6 HISTORICAL fMRI RESULTS",
        f"Project root: {ROOT}",
        "This is a discovery report, NOT a validated experiment or new simulation.",
        "Only notebook text and saved textual outputs are inspected.",
        "",
    ]
    total = Counter()
    for name in NOTEBOOKS:
        p = ROOT / name
        log.append("=" * 76)
        log.append(f"NOTEBOOK: {p}")
        if not p.is_file():
            log.append("STATUS: NOT FOUND")
            continue
        try:
            nb = json.loads(p.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            log.append(f"STATUS: unreadable JSON: {exc}")
            continue
        cells = nb.get("cells", [])
        n_outputs = sum(bool(output_text(c)) for c in cells)
        log.append(f"Cells: {len(cells)}, cells with saved textual output: {n_outputs}")
        labels = Counter()
        matches = []
        for ix, cell in enumerate(cells, 1):
            for typ, txt in [("CODE/MARKDOWN", as_text(cell.get("source"))), ("SAVED_OUTPUT", output_text(cell))]:
                if not txt:
                    continue
                e = evidence(txt, max_hits=4)
                # Save high signal examples per cell, not every mention of F1.
                if e:
                    matches.append((ix, typ, e))
                    for label, _ in e:
                        labels[f"{typ}:{label}"] += 1
                        total[f"{typ}:{label}"] += 1
        log.append("Evidence categories: " + (", ".join(f"{k}={v}" for k, v in labels.most_common()) or "none"))
        # Prioritize saved output (actual reported results) over source code (intent only).
        matches.sort(key=lambda v: (0 if v[1] == "SAVED_OUTPUT" else 1, v[0]))
        for ix, typ, hits in matches[:50]:
            log.append(f"  CELL {ix} [{typ}]")
            seen = set()
            for label, ctx in hits:
                if label in seen:
                    continue
                seen.add(label)
                log.append(f"    [{label}] {ctx[:290]}")
        if len(matches) > 50:
            log.append(f"  ... {len(matches)-50} matching cells not printed; audit source notebook if needed.")
    log.append("=" * 76)
    log.append("TOTAL EVIDENCE CATEGORIES:")
    for key, n in total.most_common():
        log.append(f"  {key}: {n}")
    log.append("")
    log.append("CAUTION: A mention of historical 0.97/0.62 is not evidence of 28 individual F1 values.")
    log.append("Do not transfer Q10/Q11/Q12 metrics into the ORIGINAL fMRI table.")
    OUT.write_text("\n".join(log) + "\n", encoding="utf-8")
    print("Scan complete. No training was performed.")
    for p in [ROOT / name for name in NOTEBOOKS]:
        print("FOUND" if p.is_file() else "MISSING", p.name)
    print("Audit report:", OUT)
    print("Notebooks were inspected for saved outputs, per-file metrics, graph sizes and original 70-epoch settings.")
    print("To view: Get-Content .\\Q6_notebook_evidence.txt | Select-Object -First 130")


if __name__ == "__main__":
    scan()
