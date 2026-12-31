"""Matplotlib rendering of the two cross-axis figure specs.

The ``cross_v_trends`` and ``algo_boundary_interaction`` figures share this
non-trivial split-legend / signed-bar rendering, so it lives here as a helper
library; the thin ``figure_cross_v_trends.py`` and
``figure_algo_boundary_interaction.py`` drivers call :func:`render_trend` /
:func:`render_interaction`, mirroring how every other figure script is its own
standalone driver. All data shaping lives in :mod:`figspec`, which is
backend-free.

Rendering is deterministic — the headless ``Agg`` backend, fixed figure sizes,
and a suppressed PDF ``CreationDate`` — so regenerating a figure from unchanged
inputs produces stable bytes. matplotlib is provided by the ``results``
optional-dependency extra; CI installs it via ``uv sync --all-extras --dev``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import style
from _corpora import CORPUS_LABEL
from matplotlib.lines import Line2D

if TYPE_CHECKING:
    from pathlib import Path

    import figspec
    from matplotlib.figure import Figure

style.apply_base_style()

_SAVE_METADATA = {"CreationDate": None}

# Palette and display names come from the shared modules: corpus colour+marker
# and boundary linestyle from style, the corpus labels from _corpora (so the text
# and figure surfaces spell the four corpora the same).
_CORPUS_COLOR = style.CORPUS_COLOR
_CORPUS_MARKER = style.CORPUS_MARKER
_BOUNDARY_STYLE = style.BOUNDARY_STYLE
_BOUNDARY_LABEL = style.BOUNDARY_LABEL


def render_trend(spec: figspec.TrendFigureSpec, path: Path) -> Path:
    """Render the cross-``V`` trend figure (one panel per measurement)."""
    n = max(len(spec.panels), 1)
    fig, axes = plt.subplots(1, n, figsize=(style.PAGE_WIDTH, 2.50), squeeze=False)
    corpora: list[str] = []
    letters = "abcdefghij"
    all_vs = sorted(
        {x for panel in spec.panels for series in panel.series for x in series.xs}
    )
    for idx, (ax, panel) in enumerate(zip(axes[0], spec.panels, strict=False)):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=style.GRID_GRAY, lw=0.55, zorder=0)
        for series in panel.series:
            if series.corpus not in corpora:
                corpora.append(series.corpus)
            ax.plot(
                series.xs,
                series.ys,
                color=_CORPUS_COLOR.get(series.corpus, "#444444"),
                linestyle=_BOUNDARY_STYLE.get(series.boundary, ":"),
                marker=_CORPUS_MARKER.get(series.corpus, "o"),
                markersize=4.5,
                linewidth=1.35,
                label="_nolegend_",
            )
        if panel.threshold is not None:
            ax.axhline(
                panel.threshold, color=style.REF_GRAY, linewidth=0.85, linestyle=":"
            )
            if panel.threshold_label is not None:
                ax.text(
                    0.98,
                    panel.threshold,
                    panel.threshold_label,
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="bottom",
                    fontsize=6.8,
                    color=style.REF_GRAY,
                )
        ax.set_xscale("log", base=2)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.10)
        ax.set_xticks(all_vs, [str(int(v)) for v in all_vs])
        ax.tick_params(axis="x", which="minor", length=0)
        ax.tick_params(axis="both", labelsize=7.2)
        ax.set_xlabel("vocabulary size $V$", fontsize=7.8)
        ax.set_title(f"({letters[idx]}) {panel.label}", loc="left", fontsize=8.4)
        style.despine(ax)
    axes[0][0].set_ylabel("value", fontsize=8.0)

    corpus_handles = [
        Line2D(
            [0],
            [0],
            color=_CORPUS_COLOR.get(c, "#444444"),
            marker=_CORPUS_MARKER.get(c, "o"),
            linestyle="",
            markersize=5.5,
            label=CORPUS_LABEL.get(c, c),
        )
        for c in corpora
    ]
    boundary_handles = [
        Line2D(
            [0],
            [0],
            color=style.MUTED_INK,
            linestyle=_BOUNDARY_STYLE[b],
            linewidth=1.3,
            label=_BOUNDARY_LABEL[b],
        )
        for b in ("nmb", "mb")
    ]
    fig.legend(
        handles=corpus_handles + boundary_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=len(corpus_handles) + 2,
        fontsize=7.3,
        handletextpad=0.35,
        columnspacing=1.0,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.11, 1, 1), w_pad=1.0)
    return _save(fig, path)


def render_interaction(spec: figspec.InteractionSpec, path: Path) -> Path:
    """Render the algorithm×boundary interaction (NMB − MB) as a 1×N strip."""
    n = max(len(spec.panels), 1)
    fig, axes = plt.subplots(
        1, n, figsize=(style.PAGE_WIDTH, 2.38), sharex=True, squeeze=False
    )
    corpora: list[str] = []
    vocab_sizes: set[int] = set()
    letters = "abcdefghij"
    for idx, (ax, panel) in enumerate(zip(axes[0], spec.panels, strict=False)):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=style.GRID_GRAY, lw=0.55, zorder=0)
        by_corpus: dict[str, list[figspec.InteractionBar]] = {}
        for bar in panel.bars:
            by_corpus.setdefault(bar.corpus, []).append(bar)
            vocab_sizes.add(bar.vocab_size)
        for corpus, cbars in by_corpus.items():
            if corpus not in corpora:
                corpora.append(corpus)
            pts = sorted(cbars, key=lambda b: b.vocab_size)
            ax.plot(
                [b.vocab_size for b in pts],
                [b.term for b in pts],
                color=_CORPUS_COLOR.get(corpus, "#444444"),
                marker=_CORPUS_MARKER.get(corpus, "o"),
                markersize=4.5,
                linewidth=1.35,
                linestyle="-",
                label="_nolegend_",
            )
        ax.axhline(0.0, color="#475569", linewidth=0.8, zorder=1)
        terms = [bar.term for bar in panel.bars] + [0.0]
        lo, hi = min(terms), max(terms)
        pad = 0.14 * ((hi - lo) or 1.0)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xscale("log", base=2)
        ax.set_title(
            f"({letters[idx]}) $\\Delta$ {panel.label}", loc="left", fontsize=8.4
        )
        ax.tick_params(axis="both", labelsize=7.2)
        ax.set_xlabel("vocabulary size $V$", fontsize=7.8)
        style.despine(ax)
    vs = sorted(vocab_sizes)
    for ax in axes[0]:
        ax.set_xticks(vs, [str(v) for v in vs])
        ax.tick_params(axis="x", which="minor", length=0)
    axes[0][0].set_ylabel("NMB $-$ MB", fontsize=8.0)
    corpus_handles = [
        Line2D(
            [0],
            [0],
            color=_CORPUS_COLOR.get(c, "#444444"),
            marker=_CORPUS_MARKER.get(c, "o"),
            linestyle="",
            markersize=5.5,
            label=CORPUS_LABEL.get(c, c),
        )
        for c in corpora
    ]
    fig.legend(
        handles=corpus_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=len(corpus_handles),
        fontsize=7.3,
        handletextpad=0.35,
        columnspacing=1.2,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.11, 1, 1), w_pad=1.0)
    return _save(fig, path)


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", metadata=_SAVE_METADATA)
    plt.close(fig)
    return path


__all__ = [
    "render_interaction",
    "render_trend",
]
