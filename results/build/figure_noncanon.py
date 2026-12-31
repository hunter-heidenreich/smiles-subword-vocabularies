"""Generate the non-canonicity write-stability figure for the appendix.

Reads the deposited per-condition non-canonicity measurements
(`data/noncanon_table.json`) and renders four dumbbell panels -- one per rewrite
axis (OpenBabel, Randomized, Kekule, Explicit-H, in mild -> catastrophic order)
-- each with one row per corpus x boundary at V=1024, joining BPE (blue) to
Unigram-LM (orange) on a *shared* bag-instability axis. Because the four axes
share the same unit, one scale carries two readings at once: the magnitude
ordering (OpenBabel mildest on the left, Explicit-H catastrophic on the right)
and, within each panel, the arm gap -- Unigram-LM is more write-stable (its
dot left of BPE's) under OpenBabel, Randomized, and Explicit-H across nearly
every condition, and closely matched to BPE under Kekule. The full 22-condition
numbers are in Table~\ref{tab:results-noncanon}. Standalone; run with:

    uv run python results/build/figure_noncanon.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import style
from _corpora import CORPUS_LABEL, CORPUS_ORDER, DUMBBELL_VOCAB, dumbbell_ys
from matplotlib.lines import Line2D

from smiles_subword.paths import RESULTS_FIGURES_DIR

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "noncanon_table.json"
ATOMIC = HERE.parent / "data" / "atomic_baseline.json"

BND_ORDER = ["nmb", "mb"]
BND_LABEL = style.BOUNDARY_LABEL
ARM_COLOR = style.ARM_COLOR
ARM_LABEL = style.ARM_LABEL
# (axis key, panel title) in mild -> catastrophic magnitude order; ringperm (the
# exact-invariant floor) is omitted, as in the table.
AXES = [
    ("obcanon", "OpenBabel"),
    ("random", "Randomized"),
    ("kekule", "Kekulé"),
    ("explicitH", "Explicit-H"),
]


def load_rows() -> list[dict]:
    records = json.loads(DATA.read_text())["matched"]
    index = {
        (r["corpus"], r["boundary"]): r
        for r in records
        if r.get("pair_status") == "matched"
        and r.get("extras_kind") is None
        and r["vocab_size"] == DUMBBELL_VOCAB
    }
    rows: list[dict] = []
    for corpus in CORPUS_ORDER:
        for i, boundary in enumerate(BND_ORDER):
            record = index.get((corpus, boundary))
            if record is None:
                continue
            rows.append(
                {
                    "corpus": corpus,
                    "label": f"{CORPUS_LABEL[corpus]}  {BND_LABEL[boundary]}",
                    "record": record,
                    "new_group": i == 0,
                }
            )
    return rows


def load_atomic() -> dict[str, dict]:
    if not ATOMIC.is_file():
        return {}
    corpora = json.loads(ATOMIC.read_text()).get("corpora", {})
    return {c: d["noncanon"]["axes"] for c, d in corpora.items()}


def main() -> int:
    rows = load_rows()
    atomic = load_atomic()
    style.apply_base_style()
    ys = dumbbell_ys(rows)

    ys_by_corpus: dict[str, list[float]] = {}
    for row, yv in zip(rows, ys, strict=True):
        ys_by_corpus.setdefault(row["corpus"], []).append(yv)

    fig, axes = plt.subplots(
        1, 4, figsize=(style.PAGE_WIDTH, 2.55), sharey=True, sharex=True
    )
    letters = "abcd"
    for idx, (ax, (axis, title)) in enumerate(zip(axes, AXES, strict=True)):
        style.despine(ax, left=True)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=style.GRID_GRAY, lw=0.55, zorder=0)
        ax.tick_params(axis="y", length=0)
        for row, yv in zip(rows, ys, strict=True):
            rec = row["record"]
            bpe, ul = rec[f"bpe_bag_{axis}"], rec[f"ul_bag_{axis}"]
            ax.plot([bpe, ul], [yv, yv], color=style.CONNECTOR_GRAY, lw=1.4, zorder=2)
            ax.scatter([bpe], [yv], color=ARM_COLOR["bpe"], s=32, zorder=3)
            ax.scatter([ul], [yv], color=ARM_COLOR["unigram"], s=32, zorder=3)
        for corpus, cys in ys_by_corpus.items():
            if corpus not in atomic or axis not in atomic[corpus]:
                continue
            xv = float(atomic[corpus][axis]["bag_instab"])
            y_lo, y_hi = min(cys), max(cys)
            ax.plot(
                [xv, xv],
                [y_lo - 0.34, y_hi + 0.34],
                color=style.REF_GRAY,
                lw=1.2,
                ls="--",
                zorder=2,
            )
            ax.scatter(
                [xv],
                [0.5 * (y_lo + y_hi)],
                marker="D",
                s=20,
                facecolors="white",
                edgecolors=style.REF_GRAY,
                linewidths=1.0,
                zorder=4,
            )
        ax.set_title(f"({letters[idx]}) {title}", loc="left", fontsize=8.4)
        ax.set_xlim(0.0, 0.9)
        ax.set_xticks([0.0, 0.3, 0.6, 0.9])

    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([row["label"] for row in rows])
    axes[0].set_ylim(min(ys) - 0.8, max(ys) + 0.8)
    fig.supxlabel(
        "bag-instability $b$ (fraction of token multiset changed on rewrite)",
        fontsize=8,
        y=0.05,
    )

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=ARM_COLOR[a],
            markeredgecolor=ARM_COLOR[a],
            markersize=7,
            label=ARM_LABEL[a],
        )
        for a in ("bpe", "unigram")
    ]
    if atomic:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="D",
                color=style.REF_GRAY,
                ls="--",
                lw=1.1,
                markerfacecolor="white",
                markeredgecolor=style.REF_GRAY,
                markersize=5.5,
                label=r"Atomic ($V{=}165$)",
            )
        )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3 if atomic else 2,
        frameon=False,
        fontsize=8,
        handletextpad=0.4,
        columnspacing=1.5,
        bbox_to_anchor=(0.5, -0.03),
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.0)
    fig.savefig(
        RESULTS_FIGURES_DIR / "noncanon_stability.pdf",
        bbox_inches="tight",
        metadata={"CreationDate": None},
    )
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
