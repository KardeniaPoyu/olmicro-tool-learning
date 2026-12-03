"""Plot the matched Olmicro experiments from the verified summary.csv."""
import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAGES = (1000, 81000, 161186)
SEEDS = (17, 47, 83)
UPDATES = (0, 8, 16, 32, 64, 128)
FORMATS = ("familiar", "question", "schema")
N = 32
SLATE = "#172B38"
GRID = "#D8E0E4"


def read_summary(path):
    table = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            key = int(r["stage"]), r["format"], r["arm"], int(r["update"]), int(r["seed"])
            if key in table:
                raise ValueError(f"Repeated summary row {key}")
            counts = {k: int(r[k]) for k in ("oracle_pair", "strict_pair", "binding4_oracle")}
            if int(r["pairs"]) != N or any(v < 0 or v > N for v in counts.values()):
                raise ValueError(f"Invalid counts or denominator at {key}")
            table[key] = counts
    return table


def seed_range(table, stage, fmt, arm, update, metric):
    scores = [table[stage, fmt, arm, update, seed][metric] for seed in SEEDS]
    return min(scores), mean(scores), max(scores)


def canvas(title, subtitle, footer):
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.6), sharey=True)
    fig.subplots_adjust(left=.083, right=.981, bottom=.255, top=.68, wspace=.12)
    fig.text(.036, .943, title, size=18, weight="bold", color=SLATE)
    fig.text(.036, .868, subtitle, size=10.5, color=SLATE)
    fig.text(.036, .048, footer, size=9.5, color=SLATE)
    for stage, ax in zip(STAGES, axes):
        ax.set_title(f"Pretraining step {stage:,}", loc="left", size=11.5, weight="bold", pad=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color(GRID)
        ax.tick_params(width=.6, length=3, color="#809099", labelsize=9)
        ax.set_axisbelow(True)
    return fig, axes


def legend(fig, ax):
    fig.legend(*ax.get_legend_handles_labels(), loc="center left", bbox_to_anchor=(.031, .792),
               ncol=2, frameon=False, fontsize=10, columnspacing=2.5, handlelength=2.5)


def learning_curves(table, out):
    fig, axes = canvas(
        "Learning to read a tool return",
        "Familiar template. Both answers must follow the changed value when the correct tool is supplied.",
        "Points show means across three training orders. Bands span their minimum and maximum.")
    for stage, ax in zip(STAGES, axes):
        for arm, label, col, marker, line in (
            ("joint", "Joint training", "#116C86", "o", "-"),
            ("read", "Answer loss only", "#A54F0C", "D", "--"),
        ):
            values = [seed_range(table, stage, "familiar", arm, n, "oracle_pair") for n in UPDATES]
            low, center, high = zip(*values)
            ax.fill_between(UPDATES, low, high, color=col, alpha=.16, linewidth=0)
            ax.plot(UPDATES, center, color=col, linewidth=1.8, linestyle=line, marker=marker,
                    markersize=6 if arm == "joint" else 3.8, markerfacecolor="white" if arm == "joint" else col,
                    label=label)
        ax.set_xticks(UPDATES)
        ax.set_xlim(-5, 133)
        ax.set_yticks(range(0, N + 1, 8))
        ax.set_ylim(-1.6, N + 1.6)
        ax.grid(axis="y", color=GRID, linewidth=.65)
    axes[0].set_ylabel("Passing questions (of 32)")
    fig.supxlabel("Fine-tuning updates (4 paired questions per update)", y=.12, size=10)
    legend(fig, axes[0])
    fig.savefig(out / "reading-curves.png", dpi=180, facecolor="white")
    plt.close(fig)


def transfer(table, out):
    fig, axes = canvas(
        "Transfer after 32 joint-training updates",
        "The same 32 questions are evaluated in each format. Only the indicated part of the input changes.",
        "Points show means across three training orders. Whiskers span their minimum and maximum.")
    fig.subplots_adjust(left=.145)
    for stage, ax in zip(STAGES, axes):
        for metric, label, col, mark, offset in (
            ("strict_pair", "Correct tool choice and both answers correct", "#303F77", "o", .12),
            ("binding4_oracle", "All four field bindings correct, correct tool supplied", "#9D3E69", "D", -.12),
        ):
            for idx, fmt in enumerate(FORMATS):
                low, center, high = seed_range(table, stage, fmt, "joint", 32, metric)
                ax.errorbar(center, 2-idx+offset, xerr=[[center-low], [high-center]], fmt=mark,
                            markersize=5.6, color=col, capsize=3, linewidth=1.4,
                            label=label if idx == 0 else None)
        ax.set_yticks([2, 1, 0], ["Familiar", "Question rephrased", "Fields renamed"])
        ax.set_ylim(-.4, 2.4)
        ax.set_xticks(range(0, N+1, 8))
        ax.set_xlim(-1.5, N+1.5)
        ax.grid(axis="x", color=GRID, linewidth=.65)
    fig.supxlabel("Passing questions (of 32)", y=.12, size=10)
    legend(fig, axes[0])
    fig.savefig(out / "format-transfer.png", dpi=180, facecolor="white")
    plt.close(fig)


def composition_curves(summary):
    with summary.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["stage"] == "161186"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.1), sharey=True)
    fig.subplots_adjust(left=.1, right=.98, bottom=.21, top=.72, wspace=.12)
    fig.suptitle("When familiar words appear in a held-out combination", x=.05, y=.97,
                 ha="left", fontsize=15, fontweight="bold", color=SLATE)
    for fold, ax in enumerate(axes):
        for field, label, color, marker in (
            ("seen_conflict_correct", "Seen combinations", "#116C86", "o"),
            ("unseen_conflict_correct", "Held-out combinations", "#A54F0C", "s"),
        ):
            values = []
            for n in UPDATES:
                group = [r for r in rows if int(r["fold"]) == fold and int(r["update"]) == n]
                if len(group) != 2 or {int(r["seed"]) for r in group} != {17, 47}:
                    raise ValueError(f"Incomplete composition summary at fold {fold}, update {n}")
                counts = [int(r[field]) for r in group]
                values.append((min(counts), mean(counts), max(counts)))
            low, center, high = zip(*values)
            ax.fill_between(UPDATES, low, high, color=color, alpha=.15, linewidth=0)
            ax.plot(UPDATES, center, color=color, marker=marker, markersize=4, label=label)
        ax.set_title(f"Mirror split {fold}", loc="left", fontsize=11)
        ax.set(xlabel="Fine-tuning updates", xticks=(0, 16, 32, 64, 128),
               yticks=(0, 8, 16, 24, 32), ylim=(-1.5, 33.5))
        ax.grid(axis="y", color=GRID)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Conflict items correct (of 32)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.04, .90),
               ncol=2, frameon=False)
    fig.text(.05, .035, "Late checkpoint. Points are means of two training orders. Shading spans those two orders.",
             fontsize=9)
    fig.savefig(summary.parent / "learning-curves.png", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"),
                        help="Results directory containing the verified summaries.")
    out = parser.parse_args().out
    table = read_summary(out / "summary.csv")
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.labelcolor": SLATE,
                         "axes.titlecolor": SLATE, "xtick.color": SLATE, "ytick.color": SLATE,
                         "text.color": SLATE})
    learning_curves(table, out)
    transfer(table, out)
    composition = out / "composition/summary.csv"
    if composition.is_file():
        composition_curves(composition)


if __name__ == "__main__":
    main()
