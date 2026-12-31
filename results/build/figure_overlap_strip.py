"""Generate the vocabulary-overlap figure for the paper.

Reads the deposited per-condition Jaccard measurements
(`data/jaccard_table.json`) and renders ``overlap_strip.pdf``, a two-panel
figure on a shared linear y-axis: frequency-weighted ``J_w`` | unweighted ``J``.

Each panel plots all 22 matched conditions; x = target vocabulary size,
colour *and marker shape* = corpus (Okabe-Ito, colourblind-safe), marker fill =
boundary policy (filled = NMB, open = MB). Standalone; run with:

    uv run python results/build/figure_overlap_strip.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import style
from _corpora import CORPUS_LABEL, CORPUS_ORDER
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from smiles_subword.paths import RESULTS_FIGURES_DIR

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "jaccard_table.json"

CORPUS_COLOR = style.CORPUS_COLOR
CORPUS_DODGE = {"pubchem": -0.27, "zinc22": -0.09, "coconut": 0.09, "real_space": 0.27}
V_LEVELS = [256, 512, 1024, 2048]


def corpus_key(name: str) -> str:
    n = name.lower()
    for key in CORPUS_ORDER:
        if n.startswith(key):
            return key
    raise ValueError(f"unrecognised corpus: {name!r}")


def load_conditions() -> list[dict]:
    records = json.loads(DATA.read_text())["matched"]
    return [
        r
        for r in records
        if r.get("pair_status") == "matched" and r.get("extras_kind") is None
    ]


def draw(ax, rows, mkey):
    ax.set_axisbelow(True)
    ax.grid(axis="y", which="major", color=style.GRID_GRAY, lw=0.55, zorder=0)
    for i in range(len(V_LEVELS)):  # faint alternating per-V bands
        if i % 2 == 1:
            ax.axvspan(i - 0.45, i + 0.45, color="#F6F8FB", zorder=0)
    for r in rows:
        ck = corpus_key(r["corpus"])
        x = V_LEVELS.index(r["vocab_size"]) + CORPUS_DODGE[ck]
        nmb = r["boundary"] == "nmb"
        # Marker *shape* carries corpus (matching style.CORPUS_MARKER and the
        # cross-V trend figure), so a shape means the same thing across figures;
        # marker *fill* carries the boundary policy (filled = NMB, open = MB).
        ax.scatter(
            [x],
            [r[mkey]],
            marker=style.CORPUS_MARKER[ck],
            s=27,
            facecolors=(CORPUS_COLOR[ck] if nmb else "white"),
            edgecolors=CORPUS_COLOR[ck],
            linewidths=1.0,
            zorder=3,
        )
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
    ax.minorticks_off()
    ax.set_xticks(range(len(V_LEVELS)))
    ax.set_xticklabels([str(v) for v in V_LEVELS])
    ax.set_xlim(-0.65, 3.8)
    ax.set_xlabel("target vocabulary size $V$")


def make(lkey, rkey, ltitle, rtitle, out):
    rows = load_conditions()
    style.apply_base_style()
    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(style.PAGE_WIDTH, 2.95), sharey=True
    )
    style.despine(ax_l)
    style.despine(ax_r)
    draw(ax_l, rows, lkey)
    draw(ax_r, rows, rkey)
    ax_l.set_title(f"(a) {ltitle}", loc="left", fontsize=8.8)
    ax_r.set_title(f"(b) {rtitle}", loc="left", fontsize=8.8)
    ax_l.set_ylabel("Vocabulary overlap (Jaccard)")

    corpus_h = [
        Line2D(
            [0],
            [0],
            marker=style.CORPUS_MARKER[k],
            color="w",
            markerfacecolor=CORPUS_COLOR[k],
            markeredgecolor=CORPUS_COLOR[k],
            markersize=6,
            label=CORPUS_LABEL[k],
        )
        for k in CORPUS_ORDER
    ]
    # Boundary key: a single neutral shape distinguished only by fill, so it reads
    # as "fill = boundary" and never implies a corpus (which shape now carries).
    bound_h = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="0.45",
            markeredgecolor="0.45",
            markersize=6,
            label="NMB",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="white",
            markeredgecolor="0.45",
            markersize=6,
            label="MB",
        ),
    ]
    corpus_leg = fig.legend(
        handles=corpus_h,
        ncol=len(corpus_h),
        loc="upper center",
        bbox_to_anchor=(0.35, 1.01),
        frameon=False,
        fontsize=7.2,
        handletextpad=0.25,
        columnspacing=1.0,
    )
    fig.add_artist(corpus_leg)
    fig.legend(
        handles=bound_h,
        ncol=len(bound_h),
        loc="upper center",
        bbox_to_anchor=(0.81, 1.01),
        frameon=False,
        fontsize=7.2,
        handletextpad=0.25,
        columnspacing=1.0,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    fig.savefig(
        RESULTS_FIGURES_DIR / out, bbox_inches="tight", metadata={"CreationDate": None}
    )
    plt.close(fig)


def main() -> int:
    # Frequency-weighted overlap leads (left); unweighted on the right.
    make(
        "weighted_jaccard",
        "jaccard",
        r"Frequency-weighted ($J_{\mathrm{w}}$)",
        r"Unweighted ($J$)",
        "overlap_strip.pdf",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
