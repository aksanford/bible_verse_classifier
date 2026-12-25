"""Draw docs/figures/accuracy_vs_verses.png from the phase 6 tables (scripts/passage_report.py).

Usage:
    python scripts/passage_figure.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bible_verse_classifier import config

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#1a1a1a", "#666666", "#e6e6e6"
VERSIONS = ["KJV", "WBT", "ASV", "DBY", "YLT", "BBE", "WEB"]
TABLES = config.PROJECT_ROOT / "docs" / "results" / "cv"


def main() -> None:
    tables = {t: pd.read_csv(TABLES / f"phase6_pooling_{t}.csv").query("passages_from == 10") for t in ("seven", "kjv_web")}
    plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.25, 1]})

    lines = [("kjv_web", "product", BLUE, "o", "KJV or WEB"), ("seven", "learned", AQUA, "s", "Seven versions, corrected"),
             ("seven", "product", ORANGE, "^", "Seven versions, added up")]
    for task, rule, color, marker, label in lines:
        d = tables[task][tables[task]["rule"] == rule].sort_values("verses")
        ax.fill_between(d["verses"], 100 * d["low"], 100 * d["high"], color=color, alpha=0.15, lw=0)
        ax.plot(d["verses"], 100 * d["acc"], color=color, lw=2, marker=marker, ms=8, mec="white", mew=1.5, label=label)
        last = 100 * d["acc"].iloc[-1]
        ax.annotate(">99.9%" if 99.9 < last < 100 else f"{last:.1f}%", (10, 100 * d["acc"].iloc[-1]), xytext=(9, 0), textcoords="offset points", va="center")
    ax.set(xlabel="Consecutive verses given", ylabel="Passages assigned to the right version (%)", xticks=[1, 2, 3, 5, 10], xlim=(0.6, 11.2), ylim=(65, 101))
    ax.set_title("Each extra verse helps, the first few most", loc="left", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, loc="lower right")

    seven = tables["seven"][tables["seven"]["verses"] == 10].set_index("rule")
    before, after = (100 * seven.loc[r, [f"recall_{v}" for v in VERSIONS]].to_numpy(float) for r in ("product", "learned"))
    y = np.arange(len(VERSIONS))[::-1]
    bx.hlines(y, before, after, color="#bbbbbb", lw=2, zorder=1)
    bx.scatter(before, y, s=75, color=ORANGE, marker="^", edgecolor="white", linewidth=1.5, label="Added up", zorder=2)
    bx.scatter(after, y, s=70, color=AQUA, marker="s", edgecolor="white", linewidth=1.5, label="Corrected", zorder=3)
    bx.set(yticks=y, yticklabels=VERSIONS, xlabel="Passages of ten verses recognised (%)", xlim=(65, 101))
    bx.tick_params(axis="y", labelcolor=INK)
    bx.set_title("The correction mostly rescues the KJV", loc="left", fontsize=12, fontweight="bold")
    bx.legend(frameon=False, loc="lower left")
    for a in (ax, bx):
        a.grid(axis="y" if a is ax else "x", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.spines[["top", "right", "left"]].set_visible(False)
        a.spines["bottom"].set_color(GRID)
        a.tick_params(length=0)
    fig.tight_layout(w_pad=3)
    fig.savefig(config.PROJECT_ROOT / "docs" / "figures" / "accuracy_vs_verses.png", dpi=150)


if __name__ == "__main__":
    main()
