"""Makes the result tables and figures for the report from results/task_a.csv and task_b.csv.

Every model uses its latest run of 5 seed blocks per damage setting, so a rerun replaces the older
one. Writes to outputs/report:
- memory_labels.tex and memory_labels.pdf, the table and figure for task 1.
- cue_links.tex and cue_links.pdf, the table and figure for task 2.
- results.md, both tables in markdown for the PR.

Run from the main folder:
python analysis/report_results.py
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Write to outputs/report, or to the folder given as the first argument
OUTPUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/report")

# The seed blocks of one run, like run_gcn.py and run_links.py
BLOCKS = 5

# The three damage settings, as (damage, leak) in the results and a column title
SETTINGS = (("age", 0.3, "Leak 0.3"), ("age", 0.6, "Leak 0.6"), ("random", 0.3, "Random damage"))

# The task 1 models from the least to the most information, with their name in the report
MEMORY_MODELS = {
    "majority": "Majority label",
    "recency": "Recency",
    "degree": "Degree",
    "lookup": "Lookup",
    "label propagation": "Label propagation",
    "logistic regression": "Logistic regression",
    "random forest": "Random forest",
    "sage no links": "GraphSAGE without links",
    "logistic regression neighbours": "Logistic regression + neighbours",
    "gcn": "GCN",
    "sage": "GraphSAGE",
}

# The task 2 models, the last one is the link model ranked with task 1's P(accessible)
LINK_MODELS = {
    "random link": "Random link",
    "strongest healthy link": "Strongest healthy link",
    "busiest neighbour": "Busiest neighbour",
    "old ends": "Old ends",
    "logistic regression": "Logistic regression",
    "sage_links": "Link model",
    "sage_links_task1": "Link model × P(accessible)",
}

# The number of baselines at the top of each list, a rule splits them from the graph models
MEMORY_BASELINES = 9
LINK_BASELINES = 5

# The look of the tables, footnotesize keeps both within the text width of the report
TABLE_FONT = "\\footnotesize"
TABLE_COLUMN_GAP = "4pt"

# The look of the figures, the full text width of the report (5.5 inch) so text stays 8 pt
FIGURE_WIDTH = 5.5
MEMORY_FIGURE_HEIGHT = 2.6
CUE_FIGURE_HEIGHT = 2.0
COLOURS = {"Leak 0.3": "#2a78d6", "Leak 0.6": "#eb6834", "Random damage": "#8a8a85"}
MARKERS = {"Leak 0.3": "o", "Leak 0.6": "s", "Random damage": "^"}
MARKER_SIZE = 3.5
OFFSETS = (-0.22, 0, 0.22)
RULE_COLOUR = "#c3c2b7"
GRID_COLOUR = "#e6e5e0"
MEMORY_RANGE = (0.15, 0.85)
CUE_RANGE = (0.35, 1)
PANEL_GAP = 0.08

# Match the report's 8 pt Times text
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times", "Nimbus Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8})


def latest_runs(results):
    """The last BLOCKS rows of every model and damage setting, the most recent run."""
    return results.groupby(["model", "damage", "leak"], group_keys=False).tail(BLOCKS)


def split_by_setting(results, models, metrics):
    """Every model's blocks as one DataFrame with a column per (setting, metric), as
    {model: DataFrame}."""
    rows = {}

    # Take the rows of every model and damage setting, one column per metric
    for model in models:
        parts = {}
        for damage, leak, title in SETTINGS:
            mine = results[(results.model == model) & (results.damage == damage)
                           & (results.leak == leak)].reset_index(drop=True)
            for metric in metrics:
                parts[title, metric] = mine[metric]
        rows[model] = pd.DataFrame(parts)

    return rows


def best_models(rows, models, columns):
    """The model with the highest mean of every column, as {column: model}."""
    means = {(model, column): rows[model][column].mean() for model in models for column in columns}
    return {column: max(models, key=lambda model: means[model, column]) for column in columns}


def latex_cell(values, best):
    """Mean with the std over the blocks as a small subscript, the mean in bold when it is the best
    of its column."""
    if values.isna().all():
        return "--"
    mean = f"{values.mean():.3f}"
    std = f"{values.std():.3f}".lstrip("0")
    if best:
        mean = f"\\textbf{{{mean}}}"

    return f"{mean}$_{{\\pm{std}}}$"


def latex_table(rows, columns, models, baselines, caption, label, header):
    """A booktabs table with one row per model and one column per (setting, metric). The best mean
    of every column is bold, and a rule splits the baselines from the graph models. header is the
    LaTeX of the header rows."""
    best = best_models(rows, models, columns)
    lines = ["\\begin{table}[t]", "\\centering", TABLE_FONT,
             f"\\setlength{{\\tabcolsep}}{{{TABLE_COLUMN_GAP}}}", f"\\caption{{{caption}}}",
             f"\\label{{{label}}}", "\\begin{tabular}{l" + "c" * len(columns) + "}", "\\toprule",
             header, "\\midrule"]

    # Add a row per model, with a rule after the baselines
    for index, (model, name) in enumerate(models.items()):
        if index == baselines:
            lines.append("\\midrule")
        cells = [latex_cell(rows[model][column], best[column] == model) for column in columns]
        lines.append(" & ".join([name.replace("×", "$\\times$")] + cells) + " \\\\")

    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def markdown_table(rows, columns, models, titles):
    """The same table in markdown for the PR, mean ± std with the best mean in bold."""
    best = best_models(rows, models, columns)
    lines = ["| | " + " | ".join(titles) + " |", "|---" * (len(titles) + 1) + "|"]

    # Add a row per model, leaving a cell empty when the model has no score for it
    for model, name in models.items():
        cells = []
        for column in columns:
            values = rows[model][column]
            if values.isna().all():
                cells.append("")
                continue
            mean = f"{values.mean():.3f}"
            cells.append(f"**{mean}** ± {values.std():.3f}" if best[column] == model
                         else f"{mean} ± {values.std():.3f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    return "\n".join(lines) + "\n"


def dot_panel(axes, rows, models, metric, baselines, label):
    """Draws a dot per model and damage setting with its std over the blocks, the models top to
    bottom. A model without scores for the metric gets no dot."""
    # Draw the dots of one damage setting at a time, shifted a little so they do not overlap
    for offset, (_, _, title) in zip(OFFSETS, SETTINGS):
        scores = [rows[model][title, metric] for model in models]
        axes.errorbar([score.mean() for score in scores],
                      [index + offset for index in range(len(models))],
                      xerr=[score.std() for score in scores], fmt=MARKERS[title],
                      markersize=MARKER_SIZE, color=COLOURS[title], elinewidth=1, label=title)

    # Draw a line between the baselines and the graph models, and keep the axes quiet
    axes.axhline(baselines - 0.5, color=RULE_COLOUR, linewidth=0.8)
    axes.set_yticks(range(len(models)), list(models.values()))
    axes.set_ylim(len(models) - 0.5, -0.5)
    axes.set_xlabel(label)
    axes.grid(axis="x", color=GRID_COLOUR, linewidth=0.6)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)


def memory_figure(rows, path):
    """The task 1 models, macro F1 on the memories that were not asked."""
    figure, axes = plt.subplots(figsize=(FIGURE_WIDTH, MEMORY_FIGURE_HEIGHT))
    dot_panel(axes, rows, MEMORY_MODELS, "unobserved_macro_f1", MEMORY_BASELINES,
              "Macro F1 on memories that were not asked")
    axes.set_xlim(*MEMORY_RANGE)
    axes.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.4, 1))
    figure.tight_layout(pad=0.2)
    figure.savefig(path)


def cue_figure(rows, path):
    """The task 2 models side by side, ROC-AUC on unobserved links and hit@1."""
    figure, (auc_axes, hit_axes) = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, CUE_FIGURE_HEIGHT),
                                                sharey=True)
    dot_panel(auc_axes, rows, LINK_MODELS, "unobserved_roc_auc", LINK_BASELINES,
              "ROC-AUC on links with neither end asked")
    dot_panel(hit_axes, rows, LINK_MODELS, "all_hit_at_1", LINK_BASELINES, "Hit@1")

    # Give both panels the same range, and the names only once
    for axes in (auc_axes, hit_axes):
        axes.set_xlim(*CUE_RANGE)
    hit_axes.tick_params(axis="y", length=0)

    auc_axes.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(1, 1))
    figure.tight_layout(pad=0.2)
    figure.subplots_adjust(wspace=PANEL_GAP)
    figure.savefig(path)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    # Make the table and figure for task 1
    memory = latest_runs(pd.read_csv("results/task_a.csv"))
    memory_rows = split_by_setting(memory, MEMORY_MODELS,
                                   ("unobserved_macro_f1", "unobserved_recall_hard"))
    columns = [("Leak 0.3", "unobserved_macro_f1"), ("Leak 0.3", "unobserved_recall_hard"),
               ("Leak 0.6", "unobserved_macro_f1"), ("Random damage", "unobserved_macro_f1")]
    titles = ["Leak 0.3", "Recall hard", "Leak 0.6", "Random damage"]
    (OUTPUT / "memory_labels.tex").write_text(latex_table(
        memory_rows, columns, MEMORY_MODELS, MEMORY_BASELINES,
        "Task 1, macro F1 on the memories that were not asked, on the test patients, mean with "
        "std over 5 seed blocks as subscript. Recall hard is the share of hard to reach memories "
        "found, at leak 0.3.", "tab:memory-labels", " & ".join(["Model"] + titles) + " \\\\"))
    memory_figure(memory_rows, OUTPUT / "memory_labels.pdf")

    # Add the link model ranked with task 1's P(accessible) as its own model, without an AUC
    links = latest_runs(pd.read_csv("results/task_b.csv"))
    with_task1 = links[links.model == "sage_links"].copy()
    with_task1["model"] = "sage_links_task1"
    with_task1["all_hit_at_1"] = with_task1["all_hit_at_1_with_task1"]
    with_task1["unobserved_roc_auc"] = float("nan")
    link_rows = split_by_setting(pd.concat([links, with_task1]), LINK_MODELS,
                                 ("unobserved_roc_auc", "all_hit_at_1"))

    # Make the table and figure for task 2, with the damage settings over their two columns
    link_columns = [(title, metric) for _, _, title in SETTINGS
                    for metric in ("unobserved_roc_auc", "all_hit_at_1")]
    spans = " & ".join([""] + [f"\\multicolumn{{2}}{{c}}{{{title}}}" for _, _, title in SETTINGS])
    rules = " ".join(f"\\cmidrule(lr){{{2 + 2 * index}-{3 + 2 * index}}}"
                     for index in range(len(SETTINGS)))
    header = " & ".join(["Model"] + ["AUC", "Hit@1"] * len(SETTINGS)) + " \\\\"
    (OUTPUT / "cue_links.tex").write_text(latex_table(
        link_rows, link_columns, LINK_MODELS, LINK_BASELINES,
        "Task 2, telling working links from broken ones (ROC-AUC on links with neither end asked) "
        "and picking a cue (hit@1, the share of hard to reach memories whose top link leads to a "
        "memory closer to recall), on the test patients, mean with std over 5 seed blocks as "
        "subscript.", "tab:cue-links", f"{spans} \\\\\n{rules}\n{header}"))
    cue_figure(link_rows, OUTPUT / "cue_links.pdf")

    # Write both tables in markdown for the PR, task 1 without the recall column
    link_titles = [f"{name} {title}" for _, _, title in SETTINGS for name in ("AUC", "Hit@1")]
    (OUTPUT / "results.md").write_text(
        "**Task 1**, macro F1 on the memories that were not asked\n\n"
        + markdown_table(memory_rows, columns[:1] + columns[2:], MEMORY_MODELS,
                         ["Leak 0.3", "Leak 0.6", "Random damage"])
        + "\n**Task 2**, ROC-AUC on links with neither end asked and hit@1\n\n"
        + markdown_table(link_rows, link_columns, LINK_MODELS, link_titles))
    print("wrote", *sorted(os.listdir(OUTPUT)))


if __name__ == "__main__":
    main()
