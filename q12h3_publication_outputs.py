from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = Path("results/Q12G2_final_consolidation")
out = Path("results/Q12H3_publication")
out.mkdir(parents=True, exist_ok=True)

runs = pd.read_csv(src / "results_264.csv")
perf = pd.read_csv(src / "model_performance.csv")
pairs = pd.read_csv(src / "paired_comparisons.csv")
seed_deltas = pd.read_csv(src / "seed_level_differences.csv")

models = [
    "q9_quantum_mp",
    "q9_classical_matched_mp",
    "q9_classical_mp",
    "q9_quantum_nomp",
    "q9_classical_matched_nomp",
    "q9_classical_nomp",
]

names = {
    "q9_quantum_mp": "Quantum + MP",
    "q9_classical_matched_mp": "Classical matched + MP",
    "q9_classical_mp": "Classical + MP",
    "q9_quantum_nomp": "Quantum without MP",
    "q9_classical_matched_nomp": "Classical matched without MP",
    "q9_classical_nomp": "Classical without MP",
}

scopes = {
    "primary_16graphs_2seeds": "main",
    "robustness_4graphs_5seeds": "robustness",
}

metrics = {
    "test_f1": "F1",
    "test_average_precision": "Average Precision",
    "test_auroc": "AUROC",
}

if len(runs) != 264:
    raise RuntimeError("Expected 264 simulations")

key = ["benchmark", "graph_id", "variant", "seed"]
if runs.duplicated(key).any():
    raise RuntimeError("Duplicate simulation")

if set(runs["variant"]) != set(models):
    raise RuntimeError("Unexpected models")

params = runs.groupby("variant")["total_params"].first()
if runs.groupby("variant")["total_params"].nunique().max() != 1:
    raise RuntimeError("Inconsistent parameter counts")

if len(perf) != 24:
    raise RuntimeError("Expected 24 performance summary rows")

def write_table(scope, suffix):
    block = perf[perf["scope"] == scope].copy()
    lookup = block.set_index(["benchmark", "variant"])

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llrrrrr}",
        r"\hline",
        r"Benchmark & Architecture & Params & F1 & AP & AUROC & Train (s) \\",
        r"\hline",
    ]

    for benchmark in ["FinanceCPT", "fMRI"]:
        for model in models:
            row = lookup.loc[(benchmark, model)]
            lines.append(
                f"{benchmark} & {names[model]} & "
                f"{int(params[model])} & "
                f"{row['test_f1']:.4f} & "
                f"{row['test_average_precision']:.4f} & "
                f"{row['test_auroc']:.4f} & "
                f"{row['training_seconds']:.3f} \\\\"
            )
        lines.append(r"\hline")

    caption = (
        "Mean test performance across graph structures. "
        "Random seeds are averaged within each graph before "
        "graph-level averaging."
    )

    lines += [
        r"\end{tabular}",
        r"\caption{" + caption + "}",
        r"\label{tab:" + suffix + "_models}",
        r"\end{table*}",
    ]

    dest = out / f"table_{suffix}_models.tex"
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest

for scope, suffix in scopes.items():
    print("TABLE:", write_table(scope, suffix))

# Paired quantum-versus-matched comparisons.
focus = pairs[
    pairs["comparison"] == "Quantum MP vs Matched MP"
]

lines = [
    r"\begin{table}[t]",
    r"\centering",
    r"\small",
    r"\begin{tabular}{llrrrr}",
    r"\hline",
    r"Protocol & Dataset & Graphs & $\Delta$F1 & $\Delta$AP & $\Delta$AUROC \\",
    r"\hline",
]

for scope, label in [
    ("primary_16graphs_2seeds", "Main"),
    ("robustness_4graphs_5seeds", "Robustness"),
]:
    for benchmark in ["FinanceCPT", "fMRI"]:
        block = focus[
            (focus["scope"] == scope) &
            (focus["benchmark"] == benchmark)
        ].set_index("metric")

        deltas = [
            float(block.loc[m, "mean_delta"])
            for m in metrics
        ]
        n = int(block["n_graphs"].iloc[0])

        lines.append(
            f"{label} & {benchmark} & {n} & "
            f"{deltas[0]:+.4f} & "
            f"{deltas[1]:+.4f} & "
            f"{deltas[2]:+.4f} \\\\"
        )

lines += [
    r"\hline",
    r"\end{tabular}",
    r"\caption{Paired graph-level differences: hybrid quantum "
    r"message-passing model minus parameter-matched classical "
    r"message-passing model. The robustness protocol includes "
    r"four selected graphs and is not a separate benchmark-wide "
    r"generalization estimate.}",
    r"\label{tab:matched_differences}",
    r"\end{table}",
]

dest = out / "table_matched_differences.tex"
dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("TABLE:", dest)

# Figures showing primary performance for each metric.
primary = perf[
    perf["scope"] == "primary_16graphs_2seeds"
]

palette = [
    "#29566B",
    "#778C9A",
    "#A4B0B7",
    "#4D7790",
    "#B6A27D",
    "#D0C5AF",
]

for metric, title in metrics.items():
    fig, axes = plt.subplots(
        1, 2, figsize=(12.5, 5.2), sharey=True
    )

    xmax = float(primary[metric].max()) * 1.13
    xmax = max(xmax, 0.05)

    for ax, benchmark in zip(
        axes, ["FinanceCPT", "fMRI"]
    ):
        block = (
            primary[primary["benchmark"] == benchmark]
            .set_index("variant")
            .reindex(models)
        )

        if block[metric].isna().any():
            raise RuntimeError("Missing graph-level performance")

        y = np.arange(len(models))
        values = block[metric].to_numpy(dtype=float)

        ax.barh(y, values, color=palette, height=0.72)
        ax.set_yticks(y)
        ax.set_yticklabels([names[m] for m in models], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, xmax)
        ax.set_title(benchmark)
        ax.set_xlabel(title)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)

    fig.suptitle(
        f"Main evaluation — {title} (16 graph structures)",
        fontsize=13
    )
    fig.tight_layout()

    stem = out / f"figure_main_{metric}"
    fig.savefig(str(stem) + ".png", dpi=240, bbox_inches="tight")
    fig.savefig(str(stem) + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print("FIGURE:", stem)

# Graph-level paired AP differences in the main protocol.
base = runs[runs["seed"].isin([11, 22])]

by_graph = (
    base.groupby(
        ["benchmark", "graph_id", "variant"]
    )["test_average_precision"]
    .mean()
    .unstack("variant")
)

delta = (
    by_graph["q9_quantum_mp"]
    - by_graph["q9_classical_matched_mp"]
)

delta = delta.sort_index()

labels = []
for benchmark, graph in delta.index:
    short = (
        graph.replace("_returns30007000", "")
             .replace("random-rels_", "RR-")
    )
    labels.append(f"{benchmark} / {short}")

values = delta.to_numpy()
colors = [
    "#477B80" if v >= 0 else "#BC7973"
    for v in values
]

fig, ax = plt.subplots(figsize=(11, 8))
y = np.arange(len(values))

ax.barh(y, values, color=colors, height=0.7)
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=8)
ax.invert_yaxis()
ax.axvline(0, color="#333333", linewidth=1)
ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)
ax.set_xlabel("AP difference: Quantum MP - Classical matched MP")
ax.set_title("Paired Average Precision differences by graph")

fig.tight_layout()

stem = out / "figure_main_ap_differences_by_graph"
fig.savefig(str(stem) + ".png", dpi=240, bbox_inches="tight")
fig.savefig(str(stem) + ".pdf", bbox_inches="tight")
plt.close(fig)
print("FIGURE:", stem)

# Five-seed stability: show every paired observation.
stability = seed_deltas[
    (seed_deltas["comparison"] == "Quantum MP vs Matched MP")
    & (seed_deltas["metric"] == "test_average_precision")
].copy()

graph_groups = list(
    stability.groupby(["benchmark", "graph_id"], sort=True)
)

if len(graph_groups) != 4:
    raise RuntimeError("Expected four robustness graphs")

fig, ax = plt.subplots(figsize=(11, 5.5))

for i, ((benchmark, graph), block) in enumerate(graph_groups):
    block = block.sort_values("seed")

    if len(block) != 5:
        raise RuntimeError("Expected five seeds per graph")

    v = block["delta"].to_numpy(dtype=float)
    x = i + np.linspace(-0.13, 0.13, len(v))

    color = "#386D82" if benchmark == "FinanceCPT" else "#997B55"

    ax.scatter(x, v, s=38, color=color, zorder=3)
    ax.hlines(
        v.mean(), i-0.23, i+0.23,
        color="#222222", linewidth=2.5
    )

ax.set_xticks(np.arange(len(graph_groups)))
ax.set_xticklabels([
    f"{benchmark}\n{graph.replace('_returns30007000','')}"
    for (benchmark, graph), _ in graph_groups
], rotation=0, fontsize=8)

ax.axhline(0, color="#333333", linewidth=1)
ax.set_ylabel("Paired Average Precision difference")
ax.set_title("Five-seed robustness: points = seeds, lines = means")
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

fig.tight_layout()

stem = out / "figure_robustness_ap_five_seeds"
fig.savefig(str(stem) + ".png", dpi=240, bbox_inches="tight")
fig.savefig(str(stem) + ".pdf", bbox_inches="tight")
plt.close(fig)
print("FIGURE:", stem)

print("\n========== Q12H3 PUBLICATION REPORT ==========")
print("Main model table: PASS")
print("Robustness model table: PASS")
print("Matched comparison table: PASS")
print("Figures: 5 PNG + 5 PDF")
print("Saved:", out)
print("========== Q12H3 COMPLETED ==========")
