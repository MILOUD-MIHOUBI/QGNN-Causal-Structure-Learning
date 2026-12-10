#!/usr/bin/env python3
"""Reviewer 1 Comment 6: summarize available Q12 fMRI results by graph size.

READ ONLY on the QGNN project. Never trains models; never treats Q12 as the
original historical 28-file / 70-epoch evaluation. Writes only under the
Q6_fMRI_Analysis directory.

Expected location:
    qgnn_v2.0/Q6_fMRI_Analysis/Q6_generate_verified_graph_size.py

Requires Python standard library only.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
import math
import statistics
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "results" / "Q12F6_six_model_comparison" / "results_192.csv"
OUTPUT_CSV = HERE / "Q6_Q12_fMRI_by_graph_size.csv"
OUTPUT_TEX = HERE / "Q6_Q12_fMRI_by_graph_size.tex"
DIAGNOSTIC = HERE / "Q6_Q12_data_audit.txt"

NAME_KEYS = ("n_vars", "n_nodes", "num_nodes", "num_variables", "graph_size", "n_variables")
GRAPH_KEYS = ("graph_id", "graph", "dataset_id", "file_id", "filename", "file")
VARIANT_KEYS = ("variant", "model", "architecture", "model_name")
SEED_KEYS = ("seed", "random_seed")
F1_KEYS = ("test_f1", "f1", "f1_score")
BENCH_KEYS = ("benchmark", "dataset", "dataset_name")


def key_for(fieldnames, choices):
    norm = {str(k).strip().lower(): k for k in fieldnames or []}
    return next((norm[c] for c in choices if c in norm), None)


def read_rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames or [], list(reader)


def numeric_node(value):
    try:
        x = float(str(value).strip())
        return int(x) if x.is_integer() and 0 < x < 500 else None
    except (TypeError, ValueError):
        return None


def is_fmri(value):
    return str(value).strip().lower() in {"fmri", "f_mri"}


def fmt(v):
    return "--" if v is None or not math.isfinite(v) else f"{v:.4f}"


def make_nvars_lookup(log):
    """Use explicitly logged n_vars from other Q12 CSVs (never infer node size from filename)."""
    candidates = [
        ROOT / "results" / "Q12F6_six_model_comparison" / "summary_by_graph.csv",
        ROOT / "results" / "Q12F_matched_full_16graphs" / "results.csv",
        ROOT / "results" / "Q12F5_six_model_audit" / "recomputed_metrics.csv",
        ROOT / "results" / "Q11F_remaining_structures_batch1" / "results.csv",
        ROOT / "results" / "Q11F_remaining_structures_batch2" / "results.csv",
    ]
    lookup = defaultdict(set)
    for file in candidates:
        if not file.is_file():
            continue
        try:
            fields, rows = read_rows(file)
        except Exception as exc:
            log.append(f"Could not read auxiliary file {file}: {exc}")
            continue
        k_n = key_for(fields, NAME_KEYS)
        k_g = key_for(fields, GRAPH_KEYS)
        k_b = key_for(fields, BENCH_KEYS)
        if not (k_n and k_g and k_b):
            continue
        for row in rows:
            if is_fmri(row.get(k_b, "")):
                n = numeric_node(row.get(k_n))
                g = str(row.get(k_g, "")).strip()
                if n and g:
                    lookup[g].add(n)
        log.append(f"Metadata inspected: {file.relative_to(ROOT)}")
    return lookup


def write_csv(rows):
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["n_vars", "variant", "n_graphs", "n_runs", "mean_f1", "sd_graph_means", "min_graph_mean_f1", "max_graph_mean_f1"])
        writer.writeheader()
        writer.writerows(rows)


def write_tex(rows):
    lines = [
        "% Q12 controlled evaluation ONLY (not the original 28-file result).",
        "% Each distinct graph receives equal weight after averaging its seeds.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{fMRI performance by graph size in the controlled Q12 evaluation. The table shows the mean and sample standard deviation across distinct graph-level means, after averaging across seeds for each graph. This analysis is separate from the historical 28-file evaluation.}",
        r"\label{tab:q12_fmri_by_graph_size}",
        r"\begin{tabular}{llrrrr}",
        r"\hline",
        r"\textbf{Nodes} & \textbf{Architecture} & \textbf{Graphs} & \textbf{Runs} & \textbf{Mean F1} & \textbf{SD} \\",
        r"\hline",
    ]
    for row in rows:
        model = str(row["variant"]).replace("_", r"\_")
        lines.append(f'{row["n_vars"]} & {model} & {row["n_graphs"]} & {row["n_runs"]} & {row["mean_f1"]} & {row["sd_graph_means"]} ' + r"\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table*}"]
    OUTPUT_TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    log = [
        "Q6 AUDIT: controlled Q12 fMRI breakdown by graph size",
        "NO NEW TRAINING. THIS IS NOT THE ORIGINAL 28-FILE, 70-EPOCH ANALYSIS.",
        f"Input: {SOURCE}",
    ]
    if not SOURCE.is_file():
        log.append("MISSING: Q12F6 results_192.csv; no result was generated.")
        DIAGNOSTIC.write_text("\n".join(log) + "\n", encoding="utf-8")
        sys.exit("Source missing: " + str(SOURCE))

    fields, data = read_rows(SOURCE)
    log.append("Columns: " + ", ".join(fields))
    keys = {
        "benchmark": key_for(fields, BENCH_KEYS),
        "graph": key_for(fields, GRAPH_KEYS),
        "variant": key_for(fields, VARIANT_KEYS),
        "seed": key_for(fields, SEED_KEYS),
        "f1": key_for(fields, F1_KEYS),
        "nvars": key_for(fields, NAME_KEYS),
    }
    log.append("Resolved columns: " + str(keys))
    required = [name for name in ("benchmark", "graph", "variant", "seed", "f1") if keys[name] is None]
    if required:
        log.append("Missing columns: " + ", ".join(required))
        DIAGNOSTIC.write_text("\n".join(log) + "\n", encoding="utf-8")
        sys.exit("Required columns missing. Inspect: " + str(DIAGNOSTIC))

    metadata = make_nvars_lookup(log)
    by_graph_variant = defaultdict(list)
    graph_to_sizes = defaultdict(set)
    seen = set()
    invalid = []
    total_fmri = 0
    for row in data:
        if not is_fmri(row.get(keys["benchmark"], "")):
            continue
        total_fmri += 1
        g = str(row.get(keys["graph"], "")).strip()
        v = str(row.get(keys["variant"], "")).strip()
        seed = str(row.get(keys["seed"], "")).strip()
        unique_key = (g, v, seed)
        if unique_key in seen:
            invalid.append(f"Duplicate graph/variant/seed: {unique_key}")
            continue
        seen.add(unique_key)
        try:
            f1 = float(row.get(keys["f1"], ""))
            if not math.isfinite(f1) or not 0 <= f1 <= 1:
                raise ValueError("outside [0,1]")
        except ValueError:
            invalid.append(f"Invalid F1: {unique_key}")
            continue
        n = numeric_node(row.get(keys["nvars"])) if keys["nvars"] else None
        if n:
            graph_to_sizes[g].add(n)
        if g in metadata:
            graph_to_sizes[g].update(metadata[g])
        by_graph_variant[(g, v)].append(f1)
    log += [f"fMRI rows in input: {total_fmri}", f"Distinct fMRI graph IDs: {len({g for g,v in by_graph_variant})}", f"Architectures: {sorted({v for g,v in by_graph_variant})}"]
    log += [f"Graph {g}: sizes={sorted(graph_to_sizes.get(g, set()))}, variants={len({v for gg,v in by_graph_variant if gg==g})}" for g in sorted({g for g,v in by_graph_variant})]
    log += ["ISSUE: " + item for item in invalid]

    ambiguous = [g for g,v in by_graph_variant if len(graph_to_sizes.get(g, set())) != 1]
    if ambiguous:
        ambiguous = sorted(set(ambiguous))
        log += ["STOP: no unambiguous n_vars metadata for: " + ", ".join(ambiguous), "Add/verify n_vars in the source results or a trustworthy metadata CSV; do NOT assign graph size based on an assumed timeseries number."]
        DIAGNOSTIC.write_text("\n".join(log) + "\n", encoding="utf-8")
        print("Audit completed, but graph sizes cannot be verified:")
        print("; ".join(ambiguous))
        print("Please send the first rows/column names from results_192.csv and Q6_Q12_data_audit.txt.")
        return 1

    grouped = defaultdict(list)
    nruns = defaultdict(int)
    for (g, variant), vals in by_graph_variant.items():
        size = next(iter(graph_to_sizes[g]))
        grouped[(size, variant)].append(statistics.mean(vals))
        nruns[(size, variant)] += len(vals)

    out = []
    for (size, variant), graph_avgs in sorted(grouped.items()):
        out.append({
            "n_vars": size,
            "variant": variant,
            "n_graphs": len(graph_avgs),
            "n_runs": nruns[(size, variant)],
            "mean_f1": fmt(statistics.mean(graph_avgs)),
            "sd_graph_means": fmt(statistics.stdev(graph_avgs)) if len(graph_avgs) > 1 else "--",
            "min_graph_mean_f1": fmt(min(graph_avgs)),
            "max_graph_mean_f1": fmt(max(graph_avgs)),
        })
    write_csv(out)
    write_tex(out)
    log += [f"Generated: {OUTPUT_CSV}", f"Generated: {OUTPUT_TEX}", "IMPORTANT: Results are from the controlled Q12 evaluation; they cannot explain 0.97 versus 0.62 in the original 28-file analysis without historical individual metrics."]
    DIAGNOSTIC.write_text("\n".join(log) + "\n", encoding="utf-8")
    print("=== Q6: Q12 fMRI stratification ===")
    for row in out:
        print(f'{row["n_vars"]:>2} nodes | {row["variant"]:<30} | {row["n_graphs"]} graphs, {row["n_runs"]} runs | F1 {row["mean_f1"]} +/- {row["sd_graph_means"]}')
    print("Saved:", OUTPUT_CSV)
    print("Saved:", OUTPUT_TEX)
    print("Saved:", DIAGNOSTIC)
    print("DO NOT label this table as the original 28-file result.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
