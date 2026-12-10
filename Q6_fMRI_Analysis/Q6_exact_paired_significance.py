#!/usr/bin/env python3
# Q6: exact paired graph-level sign-flip randomization tests on the PRIMARY Q12 campaign.
# Read-only access to Q12 results. No training, no fabricated metrics.
# Python standard library only (no pandas/numpy/scipy needed).

import csv
import itertools
import math
import sys
from collections import defaultdict
from pathlib import Path

METRICS = (
    ("test_f1", "F1"),
    ("test_average_precision", "AP"),
    ("test_auroc", "AUROC"),
)
QUANTUM = "q9_quantum_mp"
CLASSICAL = "q9_classical_matched_mp"
SEEDS = {11, 22}
EXPECTED = {"fMRI": 7, "FinanceCPT": 9}

def mean(values):
    return sum(values) / len(values)

def exact_sign_flip_p(differences):
    """Exact two-sided paired sign-flip randomization p-value, including ties at equality."""
    if not differences:
        raise ValueError("No paired differences.")
    observed = abs(mean(differences))
    n = len(differences)
    extreme = 0
    for signs in itertools.product((-1, 1), repeat=n):
        statistic = abs(mean([s * d for s, d in zip(signs, differences)]))
        if statistic >= observed - 1e-12:
            extreme += 1
    return extreme / (2 ** n)

def holm_adjust(p_values):
    """Holm familywise error-rate adjustment for six pre-specified tests."""
    ordered = sorted(range(len(p_values)), key=lambda i: p_values[i])
    result = [0.0] * len(p_values)
    prior = 0.0
    m = len(p_values)
    for rank, i in enumerate(ordered):
        value = min(1.0, (m - rank) * p_values[i])
        prior = max(prior, value)
        result[i] = prior
    return result

def f4(value):
    return f"{value:.4f}"

def main():
    folder = Path(__file__).resolve().parent
    project = folder.parent
    default = project / "results" / "Q12F6_six_model_comparison" / "results_192.csv"
    input_path = Path(sys.argv[1]).expanduser().resolve() if len(sys.argv) > 1 else default
    if not input_path.is_file():
        sys.exit(f"ERROR: file not found: {input_path}\nUsage: python Q6_exact_paired_significance.py [path_to_results_192.csv]")

    with input_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        needed = {"benchmark", "graph_id", "variant", "seed", "n_vars"} | {name for name, _ in METRICS}
        missing = needed - set(reader.fieldnames or [])
        if missing:
            sys.exit(f"ERROR: missing columns: {sorted(missing)}")
        rows = list(reader)

    # Preserve full Q12 input checks, and use only the two models in our paired hypothesis.
    if len(rows) != 192:
        sys.exit(f"ERROR: expected 192 rows in PRIMARY Q12 campaign; got {len(rows)}. Check source file.")
    pairs = {}
    for row in rows:
        benchmark = row["benchmark"].strip()
        graph = row["graph_id"].strip()
        variant = row["variant"].strip()
        try:
            seed = int(float(row["seed"]))
        except (TypeError, ValueError):
            sys.exit(f"ERROR: invalid seed: {row['seed']!r}")
        if benchmark not in EXPECTED or seed not in SEEDS:
            sys.exit(f"ERROR: unexpected benchmark / seed: {benchmark}, {seed}")
        if variant not in (QUANTUM, CLASSICAL):
            continue
        key = (benchmark, graph, seed, variant)
        if key in pairs:
            sys.exit(f"ERROR: duplicate primary run: {key}")
        values = {}
        for metric, _ in METRICS:
            try:
                x = float(row[metric])
            except (TypeError, ValueError):
                sys.exit(f"ERROR: missing or invalid {metric}: {key}")
            if not math.isfinite(x) or not 0 <= x <= 1:
                sys.exit(f"ERROR: {metric} out of range for {key}: {x}")
            values[metric] = x
        try:
            n_vars = int(float(row["n_vars"]))
        except (TypeError, ValueError):
            sys.exit(f"ERROR: invalid n_vars for {key}")
        pairs[key] = {"values": values, "n_vars": n_vars}

    graph_ids = defaultdict(set)
    for benchmark, graph, seed, variant in pairs:
        graph_ids[benchmark].add(graph)
    for benchmark, count in EXPECTED.items():
        if len(graph_ids[benchmark]) != count:
            sys.exit(f"ERROR: expected {count} distinct graphs for {benchmark}, found {len(graph_ids[benchmark])}.")

    graph_diffs = []
    results = []
    for benchmark in ("fMRI", "FinanceCPT"):
        by_metric = {metric: [] for metric, _ in METRICS}
        for graph in sorted(graph_ids[benchmark]):
            graph_means = {}
            sizes = set()
            for variant in (QUANTUM, CLASSICAL):
                group = []
                for seed in sorted(SEEDS):
                    key = (benchmark, graph, seed, variant)
                    if key not in pairs:
                        sys.exit(f"ERROR: missing matching run {key}")
                    group.append(pairs[key]["values"])
                    sizes.add(pairs[key]["n_vars"])
                graph_means[variant] = {metric: mean([r[metric] for r in group]) for metric, _ in METRICS}
            if len(sizes) != 1:
                sys.exit(f"ERROR: inconsistent graph size for {benchmark}/{graph}: {sizes}")
            for metric, label in METRICS:
                q = graph_means[QUANTUM][metric]
                c = graph_means[CLASSICAL][metric]
                d = q - c
                graph_diffs.append({"benchmark": benchmark, "graph_id": graph, "n_vars": next(iter(sizes)),
                                    "metric": label, "quantum_graph_mean": f"{q:.8f}",
                                    "classical_graph_mean": f"{c:.8f}", "difference": f"{d:.8f}"})
                by_metric[metric].append(d)
        for metric, label in METRICS:
            differences = by_metric[metric]
            p_value = exact_sign_flip_p(differences)
            result = {
                "benchmark": benchmark,
                "metric": label,
                "n_graphs": len(differences),
                "mean_delta": mean(differences),
                "wins": sum(d > 1e-12 for d in differences),
                "ties": sum(abs(d) <= 1e-12 for d in differences),
                "losses": sum(d < -1e-12 for d in differences),
                "p_exact_two_sided": p_value,
            }
            results.append(result)

    adjusted = holm_adjust([r["p_exact_two_sided"] for r in results])
    for r, p_adjusted in zip(results, adjusted):
        r["p_holm_six_tests"] = p_adjusted

    output_rows = folder / "Q6_paired_graph_differences.csv"
    output_results = folder / "Q6_paired_significance.csv"
    output_report = folder / "Q6_significance_report.txt"
    output_tex = folder / "Q6_significance_table.tex"
    with output_rows.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(graph_diffs[0]))
        writer.writeheader()
        writer.writerows(graph_diffs)
    with output_results.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    header = [
        "Q6 PRIMARY Q12: EXACT PAIRED GRAPH-LEVEL SIGN-FLIP TESTS",
        f"Input: {input_path}",
        "No training. Two models: q9_quantum_mp and q9_classical_matched_mp.",
        "Each graph mean is obtained from seeds 11 and 22; graph is the pairing unit.",
        "The exact two-sided null distribution enumerates all 2^n graph-level sign flips.",
        "Holm adjustment is across six pre-specified tests (2 benchmarks x 3 metrics).",
        "Assumption: under the null, each graph-level paired difference has a symmetric sign distribution.",
        "Independence of graph structures is an assumption, not established by the dataset audit.",
        "These are exploratory tests; differences in graph size/density and sample size remain limitations.",
        "IMPORTANT: Do not replace results from any separate 0.82/0.76 or historical 0.97/0.62 experiments.",
        "",
        "benchmark  metric  n_graphs  mean_delta  wins/ties/losses  raw_p  holm_p"
    ]
    for r in results:
        header.append(f"{r['benchmark']:10} {r['metric']:6} {r['n_graphs']:8} {r['mean_delta']:+.4f}       "
                      f"{r['wins']}/{r['ties']}/{r['losses']}       {r['p_exact_two_sided']:.6f} {r['p_holm_six_tests']:.6f}")
    output_report.write_text("\n".join(header) + "\n", encoding="utf-8")
    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Exploratory Paired Graph-Level Sign-Flip Tests for Quantum + MP Versus Parameter-Matched Classical + MP Under the Primary Q12 Protocol}",
        r"\label{tab:q6_paired_significance}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{llrrrr}",
        r"\hline",
        r"\textbf{Benchmark} & \textbf{Metric} & $\boldsymbol{\Delta}$ & \textbf{Graphs} & $\boldsymbol{p}$ & $\boldsymbol{p_{\mathrm{Holm}}}$ \\",
        r"\hline",
    ]
    for r in results:
        tex.append(f"{r['benchmark']} & {r['metric']} & {r['mean_delta']:+.4f} & {r['n_graphs']} & "
                   f"{r['p_exact_two_sided']:.4f} & {r['p_holm_six_tests']:.4f} " + r"\\")
    tex += [
        r"\hline",
        r"\end{tabular}}",
        r"\vspace{1mm}",
        r"\parbox{\columnwidth}{\footnotesize\textit{Note:} Two-sided exact paired sign-flip tests use graph-level means over seeds 11 and 22. Holm adjustment is applied across six tests. Exploratory interpretation is required because the number of graph structures is small and graph independence may not hold.}",
        r"\end{table}",
    ]
    output_tex.write_text("\n".join(tex) + "\n", encoding="utf-8")
    print("\n".join(header))
    print("\nSaved:\n", output_rows, "\n", output_results, "\n", output_report, "\n", output_tex)

if __name__ == "__main__":
    main()
