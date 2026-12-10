from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import shutil
import re

src = Path("results/Q12H3_publication")
out = Path("results/Q12H4_article_assets")
out.mkdir(parents=True, exist_ok=True)

captions = {
    "table_main_models.tex":
        "Main evaluation on nine FinanceCPT and seven fMRI "
        "adjacency structures, with two seeds per graph. "
        "Seeds are averaged within each graph before "
        "averaging across graphs. AP denotes average precision.",

    "table_robustness_models.tex":
        "Targeted robustness analysis on two FinanceCPT "
        "and two fMRI structures, with five seeds per graph. "
        "These selected graphs do not constitute an "
        "independent benchmark-wide evaluation.",

    "table_matched_differences.tex":
        "Paired graph-level differences between a hybrid "
        "architecture with quantum temporal encoding and "
        "classical inter-node message passing and its "
        "parameter-matched all-classical counterpart. "
        "Positive differences favor quantum temporal "
        "encoding. Results are descriptive.",
}

for filename, caption in captions.items():
    path = src / filename

    if not path.is_file():
        raise FileNotFoundError(path)

    text = path.read_text(encoding="utf-8")

    corrected, count = re.subn(
        r"\\caption\{[^{}]*\}",
        lambda _: r"\caption{" + caption + "}",
        text
    )

    if count != 1:
        raise RuntimeError(
            f"Unexpected captions in {filename}: {count}"
        )

    if corrected.count(r"\begin{tabular}") != 1:
        raise RuntimeError("Invalid LaTeX table opening")

    if corrected.count(r"\end{tabular}") != 1:
        raise RuntimeError("Invalid LaTeX table closing")

    (out / filename).write_text(
        corrected, encoding="utf-8"
    )

    print("TABLE:", filename, "PASS")

figures = [
    "figure_main_test_f1",
    "figure_main_test_average_precision",
    "figure_main_test_auroc",
    "figure_main_ap_differences_by_graph",
    "figure_robustness_ap_five_seeds",
]

for figure in figures:
    for extension in (".png", ".pdf"):
        filename = figure + extension
        original = src / filename

        if not original.is_file():
            raise FileNotFoundError(original)

        if original.stat().st_size == 0:
            raise RuntimeError(f"Empty file: {original}")

        shutil.copy2(original, out / filename)

archive = Path("results/Q12H4_article_assets.zip")

with ZipFile(archive, "w", ZIP_DEFLATED) as zip_file:
    for item in sorted(out.iterdir()):
        if item.is_file():
            zip_file.write(item, arcname=item.name)

print("\n========== Q12H4 ARTICLE ASSETS ==========")
print("LaTeX tables:", 3)
print("Figures:", len(figures))
print("Graphic files:", len(figures) * 2)
print("Folder:", out)
print("ZIP:", archive)
print("========== Q12H4 COMPLETED ==========")
