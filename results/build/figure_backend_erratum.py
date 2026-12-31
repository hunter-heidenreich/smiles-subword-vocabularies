"""Render the v1-to-v2 backend-erratum shift figure."""

from __future__ import annotations

import json
import sys

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import style
from _corpora import CORPUS_LABEL
from matplotlib.lines import Line2D

from smiles_subword.paths import RESULTS_DATA_DIR, RESULTS_FIGURES_DIR

DATA = RESULTS_DATA_DIR / "backend_erratum.json"
OUT = RESULTS_FIGURES_DIR / "backend_erratum.pdf"
_SAVE_METADATA = {"CreationDate": None}

SELECTED_KEYS = (
    "pubchem__v1024_nmb",
    "pubchem__v1024_mb",
    "zinc22__v1024_nmb",
    "coconut__v512_nmb",
    "coconut__v1024_nmb",
    "real_space__v1024_nmb",
)


def _row_label(pair_key: str) -> str:
    if pair_key == "pubchem__v8192_nmb__convergence_anchor":
        return "PubChem 8192 NMB (anchor)"
    corpus, rest = pair_key.split("__", 1)
    v_part, bnd = rest.split("_", 1)
    return f"{CORPUS_LABEL.get(corpus, corpus)} {int(v_part[1:])} {bnd.upper()}"


def main() -> int:
    style.apply_base_style()
    payload = json.loads(DATA.read_text())
    by_key = {r["pair_key"]: r for r in payload["grid_v1_vs_v2"]}
    rows = [by_key[k] for k in SELECTED_KEYS if k in by_key]
    anchor = payload.get("scale_anchor_v1_vs_v2")
    if anchor is not None:
        rows.append(anchor)

    n = len(rows)
    ys = [float(n - i) for i in range(n - 1)] + [0.6]
    labels = [_row_label(r["pair_key"]) for r in rows]

    panels = (
        (
            r"(a) Token overlap $J_{\mathrm{w}}$",
            "v1_Jw_bpe_ul",
            "v2_Jw_bpe_ul",
            1.0,
            style.OVERLAP_COLOR,
            (-0.04, 1.04),
            [0.0, 0.25, 0.5, 0.75, 1.0],
            "overlap",
        ),
        (
            r"(b) Fertility gap rel$|\Delta f|$",
            "v1_rel_df",
            "v2_rel_df",
            100.0,
            style.GAP_COLOR,
            (0.0, 42.0),
            [0, 10, 20, 30, 40],
            "%",
        ),
        (
            r"(c) Carbonyl locality $\ell_{\mathrm{C=O}}^{\mathrm{UL}}$",
            "v1_ell_co_ul",
            "v2_ell_co_ul",
            1.0,
            style.UNIGRAM_COLOR,
            (-0.04, 1.06),
            [0.0, 0.25, 0.5, 0.75, 1.0],
            "locality",
        ),
    )

    fig, axes = plt.subplots(1, 3, figsize=(style.PAGE_WIDTH, 2.55), sharey=True)
    for ax, (title, k1, k2, scale, color, xlim, xticks, xlabel) in zip(
        axes, panels, strict=True
    ):
        style.despine(ax, left=True)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=style.GRID_GRAY, lw=0.55, zorder=0)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=7.4)
        for r, yv in zip(rows, ys, strict=True):
            v1, v2 = r.get(k1), r.get(k2)
            if v1 is None or v2 is None:
                ax.text(
                    0.5,
                    yv,
                    "—",
                    transform=ax.get_yaxis_transform(),
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color=style.CONNECTOR_GRAY,
                )
                continue
            x1, x2 = float(v1) * scale, float(v2) * scale
            ax.plot(
                [x1, x2],
                [yv, yv],
                color=style.CONNECTOR_GRAY,
                lw=1.35,
                zorder=2,
            )
            ax.scatter(
                [x1],
                [yv],
                facecolors="white",
                edgecolors=style.REF_GRAY,
                linewidths=1.2,
                s=34,
                zorder=3,
            )
            ax.scatter(
                [x2],
                [yv],
                facecolors=color,
                edgecolors=color,
                s=36,
                zorder=4,
            )
        ax.set_title(title, loc="left", fontsize=8.3)
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_xlabel(xlabel, fontsize=7.6)

    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(labels, fontsize=7.4)
    axes[0].set_ylim(min(ys) - 0.55, max(ys) + 0.65)
    axes[0].axhline(1.25, color=style.GRID_GRAY, lw=0.7, zorder=1)
    for ax in axes[1:]:
        ax.axhline(1.25, color=style.GRID_GRAY, lw=0.7, zorder=1)

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="white",
            markeredgecolor=style.REF_GRAY,
            markeredgewidth=1.2,
            markersize=6,
            label=r"v1 (HF \texttt{UnigramTrainer})",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=style.MUTED_INK,
            markeredgecolor=style.MUTED_INK,
            markersize=6,
            label="v2 (exact-seeded SentencePiece)",
        ),
    ]
    # Avoid \texttt in matplotlib mathtext by keeping plain label text.
    handles[0].set_label("v1 (HF UnigramTrainer)")
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=2,
        fontsize=7.6,
        handletextpad=0.35,
        columnspacing=1.6,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.0)
    RESULTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, format="pdf", bbox_inches="tight", metadata=_SAVE_METADATA)
    plt.close(fig)
    print(f"[erratum-fig] wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
