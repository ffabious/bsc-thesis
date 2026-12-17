#!/usr/bin/env python3
"""Regenerate the two thesis figures from the published aggregate results."""

import csv
import json

from plot_sasrec_replay import ROOT, plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

REPORT = ROOT / "reports/experiments"
FIGURES = ROOT / "thesis/figs"
BLUE, GREEN, RUST = "#234f80", "#007667", "#a24817"
METRICS = {"ndcg@10": "NDCG@10", "recall@100": "Recall@100"}


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def history_lags():
    result = json.loads((REPORT / "hybrid-staleness/results.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(6.47, 4.65), sharex="col", sharey="row")
    fig.subplots_adjust(left=.126, right=.985, bottom=.105, top=.80, wspace=.12, hspace=.16)
    panels = [
        ("events", "(a) Minimum withheld listens", ["0", "1", "5", "10", "25", "50"]),
        ("seconds", "(b) Time lag", ["0", "5 min", "30 min", "2 h", "1 d", "7 d"]),
    ]
    for col, (unit, title, labels) in enumerate(panels):
        rows = [r for r in result["conditions"] if r["unit"] in ("fresh", unit)]
        expected = [0, 1, 5, 10, 25, 50] if unit == "events" else [0, 300, 1800, 7200, 86400, 604800]
        if [r["lag"] for r in rows] != expected:
            raise ValueError(f"Unexpected lag grid for {unit}")
        axes[0, col].set_title(title, fontsize=11, pad=9)
        for i, (metric, label) in enumerate(METRICS.items()):
            ax = axes[i, col]
            ax.set_xticks(range(len(labels)), labels)
            ax.set_xlim(-.18, len(labels) - .82)
            ax.set_ylim((0, .07) if i == 0 else (0, .30))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            if col == 0:
                ax.set_ylabel(label, labelpad=5)
            ax.plot([r["long"][metric] for r in rows], "o-", color=BLUE, ms=4, label="Long only")
            ax.axhline(result["recent"][metric], ls=(0, (4, 2)), color=RUST, lw=1.5, label="Recent only")
            ax.plot([r["hybrid"][metric] for r in rows], "s-", color=GREEN, ms=4,
                    label=f"Combined (α = {result['alpha']})")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(.54, 1), columnspacing=1.4, handlelength=2.2, handletextpad=.5)
    save(fig, "history-lag")


def policy_frontiers():
    folder = REPORT / "final-user-holdout"
    with (folder / "policies.csv").open(newline="") as src:
        rows = list(csv.DictReader(src))
    frontiers = json.loads((folder / "serving-results.json").read_text())["results"]
    fig, axes = plt.subplots(2, 1, figsize=(6.47, 5.12), sharex=True)
    fig.subplots_adjust(left=.135, right=.976, top=.875, bottom=.122, hspace=.18)
    for ax, (metric, label) in zip(axes, METRICS.items(), strict=True):
        ax.set_ylabel(label, labelpad=7)
        ax.set_xlim(-.04, 2.55)
        ax.set_xticks([0, .5, 1, 1.5, 2, 2.5])
        ax.set_ylim((.009, .024) if metric == "ndcg@10" else (.058, .13))
        if metric == "ndcg@10":
            ax.set_yticks([.010, .013, .016, .019, .022])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f" if metric == "ndcg@10" else "%.2f"))
        for regime, color, marker, style in [("vector", BLUE, "o", "-"), ("list", GREEN, "^", "--")]:
            group = [r for r in rows if r["regime"] == regime]
            if len(group) != 108:
                raise ValueError(f"Incomplete policy results for {regime}")
            boundary = set(frontiers[regime]["frontiers"][metric])
            ordered = sorted(group, key=lambda r: (float(r["cost_ms"]), -float(r[metric])))
            x, y = [], []
            for row in ordered:
                cost, value = float(row["cost_ms"]), float(row[metric])
                if row["policy"] in boundary:
                    x.append(cost)
                    y.append(value)
                if row["policy"].startswith("controller/"):
                    ax.scatter(cost, value, marker="*", color=RUST, edgecolors="white", lw=.6, s=133, zorder=5)
                else:
                    ax.scatter(cost, value, marker=marker, color=color, alpha=.56, lw=0, s=16, zorder=3)
            ax.step(x, y, where="post", color=color, ls=style, lw=1.3, zorder=2)
    axes[1].set_xlabel("Mean processing time per request (ms)", labelpad=6)
    fig.legend(handles=[
        Line2D([], [], color=BLUE, marker="o", ms=5, label="Vector"),
        Line2D([], [], color=GREEN, marker="^", ms=5, ls="--", label="Vector + list"),
        Line2D([], [], color=RUST, marker="*", ms=10, ls="", label="Controller"),
    ], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.535, .99), columnspacing=1.6)
    save(fig, "policy-frontiers")


if __name__ == "__main__":
    plt.rcParams.update({
        "font.size": 10, "axes.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.edgecolor": "#98a2af", "axes.axisbelow": True,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#d9dfe5", "grid.linewidth": .65,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 5,
        "pdf.fonttype": 42, "lines.linewidth": 1.7,
    })
    history_lags()
    policy_frontiers()
