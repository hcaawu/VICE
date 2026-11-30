"""Plot the VICE / ASCE / GA Random comparison (Figure VICE_all in the paper).

Reads the .npz files written by run_paper.py.

    python experiments/plot_paper.py                 # reads results/, writes results/VICE_all.png
    python experiments/plot_paper.py --results results --out fig.pdf
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vice import PROBLEMS  # noqa: E402

try:
    import seaborn as sns

    sns.set_theme()
    sns.set_context("paper", font_scale=1.4)
except ImportError:  # seaborn only changes the look
    pass

LABELS = {"vice": "VICE", "asce": "ASCE", "ga_random": "GA Random"}
COLORS = {"vice": "tab:blue", "asce": "tab:orange", "ga_random": "tab:green"}
PANELS = [  # (problem, grid position, title)
    ("abcdxy_3x2", (0, 0), "A(a) 3-agent 2-attribute"),
    ("abcde_3x3", (0, 1), "B(a) 3-agent 3-attribute"),
    ("abcdef_4x3", (0, 2), "C 4-agent 3-attribute"),
    ("abcdpqxy_3x2", (1, 0), "A(b) 3-agent 2-attribute"),
    ("abcdexy_3x3", (1, 1), "B(b) 3-agent 3-attribute"),
]


def kilo(x, _):
    return f"{x / 1000:g}k" if x >= 10_000 else f"{x:g}"


def plot_panel(ax, problem, results_dir):
    ax.axhline(problem.max_team_score_sum, color="k", linestyle="-.", label="Maximum")
    found = []
    for method, label in LABELS.items():
        path = results_dir / f"{problem.name}_{method}.npz"
        if not path.exists():
            continue
        data = np.load(path)
        ax.plot(data["tss"], label=label, color=COLORS[method], linewidth=2.5, zorder=1)
        found += [(method, k, it, data["tss"][it]) for k, it in enumerate(data["solutions"])]

    for k, (marker, size, name) in enumerate([("*", 150, "1st Solution"), ("^", 90, "2nd Solution")]):
        points = [(method, it, y) for method, kk, it, y in found if kk == k]
        if points:
            ax.scatter([it for _, it, _ in points], [y for _, _, y in points], size, marker=marker,
                       color="k", zorder=2, label=name)
        for method, it, _ in points:
            ax.axvline(it, color=COLORS[method], linestyle="--", linewidth=1)
            # 1st solution labelled near the bottom of the axes, 2nd near the top.
            ax.annotate(f"{it}", (it, 0.92 if k else 0.03), xycoords=("data", "axes fraction"),
                        xytext=(4, 0), textcoords="offset points", color=COLORS[method],
                        fontweight="bold", fontstyle="italic", fontsize=11)
    ax.set_ylim(10, problem.max_team_score_sum + (6 if problem.max_team_score_sum > 30 else 2))
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Team Score Sum")
    ax.xaxis.set_major_formatter(FuncFormatter(kilo))
    ax.yaxis.set_major_locator(MultipleLocator(5 if problem.max_team_score_sum <= 30 else 10))
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.1), fontsize=9)  # leave room for labels


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=None, help="default: <results>/VICE_all.png")
    args = parser.parse_args()

    fig, axes = plt.subplots(2, 3, figsize=(18, 8.5))
    for name, (r, c), title in PANELS:
        plot_panel(axes[r, c], PROBLEMS[name], args.results)
        axes[r, c].set_title(title, fontweight="bold")

    table = axes[1, 2]
    table.axis("off")
    rows = [["Panel", "Genes", "Design options"]]
    for name, _, title in sorted(PANELS, key=lambda panel: panel[2]):
        p = PROBLEMS[name]
        mantissa, exponent = f"{p.n_designs:.1e}".split("e")
        rows.append([title.split()[0], "{" + ",".join(p.genes) + "}", f"≈ {mantissa} × 10^{int(exponent)}"])
    t = table.table(cellText=rows, loc="center", cellLoc="left", edges="open")
    t.auto_set_font_size(False)
    t.set_fontsize(13)
    t.scale(1, 2)

    fig.tight_layout()
    out = args.out or args.results / "VICE_all.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
