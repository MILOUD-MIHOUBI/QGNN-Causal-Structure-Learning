#!/usr/bin/env python3
"""Reviewer 1, Comment 6: graph-size analysis of ORIGINAL fMRI per-file results.

Input: CSV with one row per original fMRI time-series file.
Required columns: filename (or file), n_nodes (or num_nodes), and f1
                 OR tp, fp, fn to compute f1.
Optional: n_edges (actual number of evaluated edges) for the exact weighted mean.

Usage:
    python fmri_original_graph_size_analysis.py original_fmri_per_file.csv
    python fmri_original_graph_size_analysis.py original_fmri_per_file.csv --out-dir Q6_results

Do NOT feed Q12 graph-seed runs into this script; the reviewer asks about
original file-level scores underlying the historical 0.97 vs 0.62 comparison.
"""
import argparse
import math
from pathlib import Path
import re
import sys

import pandas as pd

SIZES = (5, 10, 15, 50)
ALIASES = {
    "filename": ("filename", "file", "file_name", "timeseries", "dataset_file", "source_file", "dataset"),
    "n_nodes": ("n_nodes", "num_nodes", "nodes", "graph_size", "num_variables", "n_variables", "n_vars"),
    "f1": ("f1", "f1_score", "f1score", "test_f1", "edge_f1"),
    "tp": ("tp", "true_positives", "true_positive"),
    "fp": ("fp", "false_positives", "false_positive"),
    "fn": ("fn", "false_negatives", "false_negative"),
    "n_edges": ("n_edges", "evaluated_edges", "test_n_edges", "total_edges", "edge_count", "num_evaluated_edges"),
}


def normalise(name):
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def locate(df, field):
    by_normal = {normalise(k): k for k in df.columns}
    return next((by_normal[a] for a in ALIASES[field] if a in by_normal), None)


def fmt(x, digits=4):
    return "--" if pd.isna(x) else f"{x:.{digits}f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="CSV with the original fMRI file-level metrics")
    parser.add_argument("--out-dir", default="Q6_fMRI_graph_size", help="Output folder")
    args = parser.parse_args()

    source = Path(args.input)
    if not source.is_file():
        sys.exit(f"File not found: {source}")
    df = pd.read_csv(source)
    renamed = {}
    for key in ALIASES:
        col = locate(df, key)
        if col is not None:
            renamed[col] = key
    df = df.rename(columns=renamed)

    if "n_nodes" not in df:
        sys.exit("Missing n_nodes column: provide the number of variables for each original fMRI file.")
    if "f1" not in df and not all(k in df for k in ("tp", "fp", "fn")):
        sys.exit("Missing F1: provide f1 or tp, fp, fn for each original fMRI file.")
    if "filename" not in df:
        sys.exit("Missing filename column: unique original time-series filenames are required.")

    df["filename"] = df["filename"].astype(str).str.strip()
    df["n_nodes"] = pd.to_numeric(df["n_nodes"], errors="raise").astype(int)
    if "f1" in df:
        df["f1"] = pd.to_numeric(df["f1"], errors="raise")
    else:
        for key in ("tp", "fp", "fn"):
            df[key] = pd.to_numeric(df[key], errors="raise")
        den = 2 * df["tp"] + df["fp"] + df["fn"]
        df["f1"] = (2 * df["tp"] / den.where(den != 0)).fillna(0.0)

    if df[["filename", "n_nodes", "f1"]].isna().any().any():
        sys.exit("Null values in required columns: fix the source data before reporting results.")
    if df["filename"].duplicated().any():
        repeats = df.loc[df["filename"].duplicated(), "filename"].tolist()
        sys.exit(f"Repeated filenames (the ORIGINAL evaluation must have one row/file): {repeats}")
    if not df["f1"].between(0, 1).all():
        sys.exit("Some F1 values are outside [0,1]. Do not mix percentages with proportions.")
    unrecognised = sorted(set(df["n_nodes"]) - set(SIZES))
    if unrecognised:
        sys.exit(f"Unexpected graph sizes {unrecognised}. Inspect original source data.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = len(df)
    if counts != 28:
        print(f"WARNING: {counts} unique files, but the manuscript reports 28. Check exclusions/duplicates.")

    grouped = df.groupby("n_nodes")["f1"].agg(
        n_files="count", mean_f1="mean", std_f1="std", min_f1="min", max_f1="max"
    ).reindex(SIZES)
    grouped["n_files"] = grouped["n_files"].fillna(0).astype(int)
    grouped.to_csv(out_dir / "fmri_f1_by_graph_size.csv", float_format="%.6f")
    df.to_csv(out_dir / "fmri_per_file_validated.csv", index=False)

    macro = df["f1"].mean()
    weighted = None
    if "n_edges" in df:
        df["n_edges"] = pd.to_numeric(df["n_edges"], errors="raise")
        if df["n_edges"].gt(0).all():
            weighted = (df["f1"] * df["n_edges"]).sum() / df["n_edges"].sum()
        else:
            sys.exit("n_edges must contain strictly positive counts for every file.")

    print("\nORIGINAL fMRI — GROUPED BY GRAPH SIZE")
    print(grouped.to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"\nFiles: {counts}; file-unweighted mean F1: {macro:.6f}")
    if weighted is None:
        print("Weighted mean F1 NOT computed: supply the actual n_edges column used historically.")
    else:
        print(f"Edge-count-weighted mean F1: {weighted:.6f}")
    print("Historical targets (approximate): unweighted F1 0.97, weighted F1 0.62.")
    print("If they differ substantially, inspect original code, inclusion and weighting rules.")

    rows = []
    for size in SIZES:
        rec = grouped.loc[size]
        range_value = "--" if not rec["n_files"] else f"{fmt(rec['min_f1'])}--{fmt(rec['max_f1'])}"
        rows.append(f"{size} & {int(rec['n_files'])} & {fmt(rec['mean_f1'])} & {fmt(rec['std_f1'])} & {range_value} \\\\")

    latex = """% Original fMRI results only; not Q12.
\\begin{table}[t]
\\centering
\\footnotesize
\\caption{Original QGNN fMRI F1-score by graph size (file-level analysis).}
\\label{tab:fmri_graph_size_original}
\\begin{tabular}{ccccc}
\\hline
\\textbf{Nodes} & \\textbf{Files} & \\textbf{Mean F1} & \\textbf{Std. dev.} & \\textbf{F1 range} \\\\
\\hline
""" + "\n".join(rows) + "\n" + """\\hline
\\end{tabular}
\\vspace{1mm}
\\parbox{\\linewidth}{\\footnotesize\\textit{Note:} Statistics are computed from the original file-level fMRI experiment; standard deviation is the sample standard deviation across files of the same size.}
\\end{table}
"""
    (out_dir / "fmri_graph_size_table.tex").write_text(latex, encoding="utf-8")
    print(f"\nCreated: {out_dir / 'fmri_f1_by_graph_size.csv'}")
    print(f"Created: {out_dir / 'fmri_graph_size_table.tex'}")


if __name__ == "__main__":
    main()
