"""Render the scale figure (Figure~\\ref{fig:scale}).

Panels on a shared log-V axis for PubChem (NMB), spanning the headline grid
plus the V=8192 convergence anchor, answering the two questions scale raises:

- **Left (type vs token-weighted divergence):** the frequency-weighted overlap
  ``J_w`` (solid) and unweighted type overlap ``J`` (dashed), plus the relative
  granularity gap ``rel|df|`` against V, stacked on separate y-axes. As V grows
  to 8192 (eight times the headline vocabulary), ``J`` falls from 0.42 to 0.16
  while ``J_w`` rises from 0.57 to 0.64 and ``rel|df|`` holds near 6--8%.
- **Right (tail safety ceiling):** the F95_100 learnability clearance for each
  arm against V, with the 0.95 bar. Unigram-LM crosses below 0.95 at V=2048 and
  BPE at V=8192, so the anchor already sits past where all embeddings clear the
  training-frequency threshold.

Reproducible: every value is read from the committed deposits (the per-condition
overlap/fertility tables and the F95 audit JSONs), the headless Agg backend and a
suppressed PDF creation date make the bytes deterministic.

Usage::

    uv run python results/build/figure_scale_anchor.py
"""

from __future__ import annotations

import json
import sys

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import style

from smiles_subword.paths import RESULTS_DATA_DIR, RESULTS_FIGURES_DIR

style.apply_base_style()

_SAVE_METADATA = {"CreationDate": None}
_BPE_COLOR = style.BPE_COLOR
_UL_COLOR = style.UNIGRAM_COLOR
_JW_COLOR = style.OVERLAP_COLOR
_FERT_COLOR = style.GAP_COLOR

# PubChem NMB is the only corpus whose Unigram arm reaches the full target at
# every studied V (so the size asymmetry never confounds the trend) and the one
# the anchor extends; the headline series is the grid plus the anchor.
_CORPUS = "pubchem"
_BOUNDARY = "nmb"
_SERIES_KINDS = {None, "large_v_anchor"}
# F95 deposits tag the grid points "headline", the V=2048 pair "sensitivity", and
# the anchor "extras_large_v_anchor"; the noise extras (subsample/size-matched/
# size-sweep) share a V with a grid cell and must be excluded so they do not
# clobber the series.
_F95_TIERS = {"headline", "sensitivity", "extras_large_v_anchor"}
_F95_BAR = 0.95


def _table_series(table_name: str, value_key: str) -> dict[int, float]:
    """Map V -> value for the PubChem-NMB grid + anchor row of a deposit table."""
    table = json.loads((RESULTS_DATA_DIR / f"{table_name}.json").read_text())
    out: dict[int, float] = {}
    for r in table["matched"]:
        if (
            r["corpus"] == _CORPUS
            and r["boundary"] == _BOUNDARY
            and r.get("extras_kind") in _SERIES_KINDS
        ):
            out[int(r["vocab_size"])] = float(r[value_key])
    return out


def _f95_series() -> dict[str, dict[int, float]]:
    """Map arm -> {V -> F95_100 clearance} from the PubChem-NMB F95 deposits."""
    out: dict[str, dict[int, float]] = {"bpe": {}, "unigram": {}}
    for path in sorted((RESULTS_DATA_DIR / "f95").glob("pubchem__*_nmb*.json")):
        d = json.loads(path.read_text())
        if d.get("boundary") != _BOUNDARY or d.get("tier") not in _F95_TIERS:
            continue
        out[d["arm"]][int(d["vocab_size"])] = float(d["headline_clearance"])
    return out


def _line(ax: plt.Axes, series: dict[int, float], **kw: object) -> None:
    vs = sorted(series)
    ax.plot(vs, [series[v] for v in vs], marker="o", **kw)  # type: ignore[arg-type]


def main() -> int:
    j_type = _table_series("jaccard_table", "jaccard")
    jw = _table_series("jaccard_table", "weighted_jaccard")
    fert = _table_series("fertility_table", "delta_fertility_relative")
    f95 = _f95_series()

    vs = sorted(jw)

    fig = plt.figure(figsize=(style.PAGE_WIDTH, 2.90))
    gs = fig.add_gridspec(2, 2, wspace=0.30, hspace=0.22)
    ax_jw = fig.add_subplot(gs[0, 0])
    ax_fert = fig.add_subplot(gs[1, 0], sharex=ax_jw)
    ax_r = fig.add_subplot(gs[:, 1])

    _line(
        ax_jw,
        jw,
        color=_JW_COLOR,
        markersize=4.5,
        lw=1.4,
        label=r"$J_{\mathrm{w}}$ (token)",
    )
    _line(
        ax_jw,
        j_type,
        color=_JW_COLOR,
        markersize=4.5,
        lw=1.4,
        ls="--",
        alpha=0.85,
        label=r"$J$ (type)",
    )
    ax_jw.set_ylim(0.0, 1.0)
    ax_jw.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_jw.set_ylabel("overlap")
    ax_jw.set_title("(a) Type diverges; usage converges", loc="left", fontsize=8.8)
    ax_jw.legend(fontsize=7.2, loc="upper left", frameon=False, handlelength=1.8)

    _line(ax_fert, fert, color=_FERT_COLOR, markersize=4.5, lw=1.4)
    ax_fert.set_ylim(0.0, 0.15)
    ax_fert.set_yticks([0.0, 0.05, 0.10, 0.15])
    ax_fert.set_ylabel("granularity gap\nrel$|\\Delta f|$")
    ax_fert.set_xlabel("vocabulary size $V$")

    for ax in (ax_jw, ax_fert):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=style.GRID_GRAY, lw=0.55, zorder=0)
        ax.axvline(8192, color=style.CONNECTOR_GRAY, lw=0.8, ls=(0, (2, 2)), zorder=0)
    ax_jw.annotate(
        "anchor ($8\\times$)",
        xy=(8192, 0.96),
        xytext=(-4, 0),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=7.0,
        color=style.REF_GRAY,
    )

    ax_r.set_axisbelow(True)
    ax_r.grid(axis="y", color=style.GRID_GRAY, lw=0.55, zorder=0)
    ax_r.axhspan(0.0, _F95_BAR, color=style.MUTED_INK, alpha=0.05, zorder=0)
    ax_r.axhline(_F95_BAR, color=style.REF_GRAY, lw=0.85, ls=(0, (4, 2)))
    ax_r.annotate(
        "$F_{95\\%,100}$ bar ($0.95$)",
        xy=(256, _F95_BAR),
        xytext=(256, 0.85),
        fontsize=7.0,
        color=style.REF_GRAY,
    )
    _line(ax_r, f95["bpe"], color=_BPE_COLOR, markersize=4.5, lw=1.4, label="BPE")
    _line(
        ax_r,
        f95["unigram"],
        color=_UL_COLOR,
        markersize=4.5,
        lw=1.4,
        label="Unigram-LM",
    )
    ax_r.set_ylim(0.0, 1.05)
    ax_r.set_xlabel("vocabulary size $V$")
    ax_r.set_ylabel("$F_{95\\%,100}$ clearance")
    ax_r.set_title("(b) The learnable regime ends", loc="left", fontsize=8.8)
    ax_r.legend(fontsize=7.6, loc="lower left", frameon=False)

    for ax in (ax_jw, ax_fert, ax_r):
        ax.set_xscale("log", base=2)
        ax.set_xticks(vs)
        ax.set_xticklabels([str(v) for v in vs], fontsize=7.5)
        style.despine(ax)
    plt.setp(ax_jw.get_xticklabels(), visible=False)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.90, bottom=0.16)

    RESULTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_FIGURES_DIR / "scale_anchor.pdf"
    fig.savefig(out, format="pdf", metadata=_SAVE_METADATA)
    plt.close(fig)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
