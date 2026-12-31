r"""Render the results tables as ``booktabs`` LaTeX.

Pure string-building over the :mod:`extract` rows,
plus a :func:`write_tables` orchestrator that deposits the ``.tex`` files under
``results/tables/`` and a manifest sidecar so a regenerated
table can detect an upstream measurement re-run. The headline tables are the
seven measurements, the cross-arm ΔF, and the three vocabulary Jaccards.

Coordinate columns render from ``corpus``/``vocab_size``/``boundary`` (not the
raw ``pair_key``) so no LaTeX ``_``-escaping is needed; missing/undefined values
render as ``---``. Numeric precision is three decimals throughout (matching the
deposited Markdown aggregators); signed deltas carry an explicit ``+``. Flag
glyphs follow the deposit conventions: ``$\dagger$`` embedding-tail-unsafe,
``$\circ$`` marks ``J`` near the reference-overlap scale (the
no-per-cell-error-bar caveat). The tables need only packages the manuscript
already loads (``booktabs``, ``amsmath``); wiring them into the manuscript is a
separate write-up step.
"""

from __future__ import annotations

import json
from itertools import groupby, pairwise
from typing import TYPE_CHECKING, Protocol, TypeVar

import extract
from _corpora import CORPUS_LABEL

from smiles_subword.paths import RESULTS_TABLES_DIR

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

RESULTS_MANIFEST = RESULTS_TABLES_DIR / "_results_manifest.json"

TABLE_FILES = {
    "seven_measurements": "seven_measurements.tex",
    "three_jaccards": "three_jaccards.tex",
    "realized_vocab": "realized_vocab.tex",
    "fertility": "fertility_detail.tex",
    "nestedness": "nestedness_detail.tex",
    "closure": "closure_detail.tex",
    "fg_alignment": "fg_alignment_detail.tex",
    "noncanon": "noncanon_detail.tex",
    "distribution": "distribution_detail.tex",
    "absorption": "absorption_detail.tex",
    "deadzone_nsweep": "deadzone_nsweep.tex",
    "robustness_extras": "robustness_extras.tex",
}

_NA = "---"


# --------------------------------------------------------------------------- #
# Cell formatters                                                             #
# --------------------------------------------------------------------------- #


def _corpus(corpus: str) -> str:
    return CORPUS_LABEL.get(corpus, corpus)


def _f(value: float | None, decimals: int = 3) -> str:
    return _NA if value is None else f"{value:.{decimals}f}"


def _sf(value: float | None, decimals: int = 3) -> str:
    # Math mode so the leading sign is a true $+$/$-$, not an ASCII hyphen.
    return _NA if value is None else f"${value:+.{decimals}f}$"


def _pct(value: float | None, decimals: int = 1) -> str:
    return _NA if value is None else rf"{value * 100:.{decimals}f}\%"


def _count(value: int | None) -> str:
    # Thousands separators on counts (matches the prose); V stays bare elsewhere.
    return _NA if value is None else f"{value:,}"


def _table_float(
    *,
    caption: str,
    label: str,
    colspec: str,
    header: str,
    body: Sequence[str],
    note: str,
    fit_to_width: bool = False,
    font_size: str = r"\footnotesize",
    tabcolsep: str | None = None,
    arraystretch: str = "1.08",
) -> str:
    """Render one booktabs table float with optional threeparttable notes."""
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \begin{threeparttable}",
        rf"  \caption{{{caption}}}",
        rf"  \label{{{label}}}",
        rf"  {font_size}",
        rf"  \renewcommand{{\arraystretch}}{{{arraystretch}}}",
    ]
    if tabcolsep is not None:
        lines.append(rf"  \setlength{{\tabcolsep}}{{{tabcolsep}}}")
    if fit_to_width:
        lines.append(
            r"  \resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%"
        )
    lines += [
        rf"  \begin{{tabular}}{{@{{}}{colspec}@{{}}}}",
        r"    \toprule",
        f"    {header} \\\\",
        r"    \midrule",
    ]
    lines += [f"    {row}" for row in body]
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}%" if fit_to_width else r"  \end{tabular}",
    ]
    if fit_to_width:
        lines.append(r"  }")
    if note:
        lines += [
            r"  \begin{tablenotes}[flushleft]",
            r"    \scriptsize\color{tblnote}\setlength{\itemsep}{1pt}",
            rf"    \item \emph{{Notes.}} {note}",
            r"  \end{tablenotes}",
        ]
    lines += [r"  \end{threeparttable}", r"\end{table}"]
    return "\n".join(lines) + "\n"


class _HasCorpusAndVocab(Protocol):
    # Read-only members so frozen-dataclass rows match.
    @property
    def corpus(self) -> str: ...

    @property
    def vocab_size(self) -> int: ...


_RowT = TypeVar("_RowT", bound=_HasCorpusAndVocab)


def _corpus_vocab_multirow_body(
    rows: Sequence[_RowT],
    row_fn: Callable[[_RowT, str, str], str],
) -> list[str]:
    """Group rows by corpus and consecutive ``vocab_size`` using ``\\multirow``."""
    body: list[str] = []
    for c_idx, (corpus, c_iter) in enumerate(groupby(rows, key=lambda r: r.corpus)):
        if c_idx > 0:
            body.append(r"\addlinespace")
        c_rows = list(c_iter)
        c_label = _corpus(corpus)
        c_cell_first = (
            rf"\multirow{{{len(c_rows)}}}{{*}}{{{c_label}}}"
            if len(c_rows) > 1
            else c_label
        )
        emitted_corpus = False
        for vocab, v_iter in groupby(c_rows, key=lambda r: r.vocab_size):
            v_rows = list(v_iter)
            v_str = str(vocab)
            v_cell_first = (
                rf"\multirow{{{len(v_rows)}}}{{*}}{{{v_str}}}"
                if len(v_rows) > 1
                else v_str
            )
            for v_idx, r in enumerate(v_rows):
                c_cell = c_cell_first if not emitted_corpus else ""
                v_cell = v_cell_first if v_idx == 0 else ""
                body.append(row_fn(r, c_cell, v_cell))
                emitted_corpus = True
    return body


def _tinted_span(ncols: int, content: str) -> str:
    return (
        rf"\rowcolor{{tbltint}}[0pt][0pt]"
        rf"\multicolumn{{{ncols}}}{{@{{}}l@{{}}}}{{{content}}} \\"
    )


def _tinted_row(
    cells: Sequence[str], *, first_align: str = "l", last_align: str = "r"
) -> str:
    first = (
        r"\rowcolor{tbltint}"
        rf"\multicolumn{{1}}{{@{{}}>{{\columncolor{{tbltint}}[0pt][\tabcolsep]}}"
        rf"{first_align}}}{{{cells[0]}}}"
    )
    last = (
        rf"\multicolumn{{1}}{{>{{\columncolor{{tbltint}}[\tabcolsep][0pt]}}"
        rf"{last_align}@{{}}}}{{{cells[-1]}}}"
    )
    return " & ".join((first, *cells[1:-1], last)) + r" \\"


# --------------------------------------------------------------------------- #
# The table renderers                                                         #
# --------------------------------------------------------------------------- #


def render_seven_measurements(rows: Sequence[extract.MeasurementRow]) -> str:
    """Render the cross-arm measurement scalars per matched cell.

    Columns follow the manuscript's split: the four direct
    contrasts ($J$, $J_{\\mathrm{w}}$, rel$|\\Delta f|$, $|\\Delta D|$) grouped
    under one spanning header, the four mechanism diagnostics ($\\Delta c_{100}$,
    $\\Delta$abs, $\\Delta$scaf, $\\Delta H_g$) under another, with ``\\multirow``
    labels on both corpus and $V$.
    """
    header = (
        r"& & & \multicolumn{4}{c}{Direct contrasts} & "
        r"\multicolumn{4}{c}{Mechanism diagnostics} \\"
        "\n    "
        r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}"
        "\n    "
        r"Corpus & $V$ & Bnd & $J$ & $J_{\mathrm{w}}$ & rel$|\Delta f|$ & "
        r"$|\Delta D|$ & $\Delta c_{100}$ & $\Delta$abs & $\Delta$scaf & "
        r"$\Delta H_g$"
    )

    def _row(r: extract.MeasurementRow, corpus_cell: str, vocab_cell: str) -> str:
        return (
            f"{corpus_cell} & {vocab_cell} & {r.boundary.upper()} & "
            f"{_f(r.jaccard)} & {_f(r.weighted_jaccard)} & "
            f"{_pct(r.rel_fertility)} & {_f(r.abs_delta_d)} & "
            f"{_sf(r.delta_f)} & {_sf(r.delta_absorbed)} & "
            f"{_f(r.delta_scaffold)} & {_f(r.delta_entropy_per_glyph)} \\\\"
        )

    body = _corpus_vocab_multirow_body(rows, _row)
    note = (
        r"Direct contrasts: $J$ unweighted and $J_{\mathrm{w}}$ token-weighted "
        r"Jaccard, $\mathrm{rel}|\Delta f|$ relative fertility gap, $|\Delta D|$ "
        r"imbalance gap. Diagnostics: $\Delta c_{100}$ clearance gap and "
        r"$\Delta$abs absorption gap (BPE $-$ UL); one-sided $\Delta$scaf (BPE) "
        r"and $\Delta H_g$ (UL). Bootstrap CIs in Appendix~\ref{app:tables}."
    )
    return _table_float(
        caption="Cross-algorithm measurements per condition (point estimates).",
        label="tab:results-seven",
        colspec="l r l r r r r r r r r",
        header=header,
        body=body,
        note=note,
        tabcolsep="4.5pt",
    )


def render_three_jaccards(rows: Sequence[extract.JaccardRow]) -> str:
    """Render the four vocabulary-Jaccard quantities table (Jaccard).

    The four overlaps form a weighting (unweighted / frequency-weighted) $\\times$
    masking (all pieces / structural only) $2\\times2$, so a spanning header groups
    them by weighting. The weighted-Jaccard bootstrap CIs are $\\le 0.002$ in every
    condition, so they are stated in the caption rather than tabulated (their two
    ``[lo, hi]`` columns otherwise drive the table past ``\\linewidth``); they stay
    in the deposits. Rows print the corpus label once per block, with the blocks
    ruled apart, so the cross-$V$/boundary trend within a corpus reads down a
    column.
    """
    header = (
        r"& & & \multicolumn{2}{c}{Unweighted} & \multicolumn{2}{c}{Freq-weighted} \\"
        "\n    "
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}"
        "\n    "
        r"Corpus & $V$ & Bnd & $J$ & $J_{\mathrm{struct}}$ & "
        r"$J_{\mathrm{w}}$ & $J_{\mathrm{w,struct}}$"
    )

    def _row(r: extract.JaccardRow, corpus_cell: str, vocab_cell: str) -> str:
        return (
            f"{corpus_cell} & {vocab_cell} & {r.boundary.upper()} & "
            f"{_f(r.jaccard)} & {_f(r.jaccard_struct)} & "
            f"{_f(r.weighted_jaccard)} & {_f(r.weighted_jaccard_struct)} \\\\"
        )

    body = _corpus_vocab_multirow_body(rows, _row)
    note = (
        r"$J$, $J_{\mathrm{w}}$ unweighted and frequency-weighted Jaccard; "
        r"$J_{\mathrm{struct}}$, $J_{\mathrm{w,struct}}$ drop bracket-internal "
        r"pieces. $J$, $J_{\mathrm{struct}}$ are exact; $J_{\mathrm{w}}$, "
        r"$J_{\mathrm{w,struct}}$ bootstrap CIs span $\le 0.002$ (in deposit)."
    )
    return _table_float(
        caption="Cross-algorithm vocabulary overlap.",
        label="tab:results-jaccards",
        colspec="l r l r r r r",
        header=header,
        body=body,
        note=note,
    )


def _load_atomic_baseline() -> dict[str, dict]:
    path = RESULTS_TABLES_DIR.parent / "data" / "atomic_baseline.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text()).get("corpora", {})


def _load_realized_dist_map() -> dict[tuple[str, int, str], dict]:
    path = RESULTS_TABLES_DIR.parent / "data" / "backend_erratum.json"
    if not path.is_file():
        return {}
    rows = json.loads(path.read_text()).get("realized_vocab_distribution", [])
    return {(r["corpus"], int(r["vocab_size"]), r["boundary"]): r for r in rows}


def render_fertility(
    rows: Sequence[extract.FertilityRow],
    *,
    atomic: dict[str, dict] | None = None,
) -> str:
    """Render the per-condition absolute fertility + compression table (Fertility)."""
    header = (
        r"& & & \multicolumn{2}{c}{$f$} & \multicolumn{2}{c}{$\tfrac{g}{t}$} & & \\"
        "\n    "
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}"
        "\n    "
        r"Corpus & $V$ & Bnd & BPE & UL & BPE & UL & $|\Delta f|$ & rel$|\Delta f|$"
    )

    def _row(r: extract.FertilityRow, corpus_cell: str, vocab_cell: str) -> str:
        fb = _mean_ci(r.bpe_fertility, r.bpe_fertility_ci, decimals=1, compact=True)
        fu = _mean_ci(
            r.unigram_fertility, r.unigram_fertility_ci, decimals=1, compact=True
        )
        gb = _mean_ci(
            r.bpe_glyphs_per_token,
            r.bpe_glyphs_per_token_ci,
            decimals=2,
            compact=True,
        )
        gu = _mean_ci(
            r.unigram_glyphs_per_token,
            r.unigram_glyphs_per_token_ci,
            decimals=2,
            compact=True,
        )
        return (
            f"{corpus_cell} & {vocab_cell} & {r.boundary.upper()} & "
            f"{fb} & {fu} & {gb} & {gu} & "
            f"{_f(abs(r.delta_fertility), 1)} & {_pct(r.rel_fertility)} \\\\"
        )

    body = _corpus_vocab_multirow_body(rows, _row)
    if atomic:
        body.append(r"\midrule")
        body.append(
            _tinted_span(
                9, r"\emph{0-merge atomic baseline ($V{=}165$, no learned pieces)}"
            )
        )
        for corpus in ("pubchem", "zinc22", "coconut", "real_space"):
            c = atomic.get(corpus)
            if c is None:
                continue
            f = c["fertility"]
            f_str = _mean_ci(
                f["fertility_mean"],
                tuple(f["fertility_ci"]),
                decimals=1,
                compact=True,
            )
            body.append(
                _tinted_row(
                    [
                        _corpus(corpus),
                        "165",
                        "---",
                        f_str,
                        "---",
                        "1.00",
                        "---",
                        "---",
                        "---",
                    ]
                )
            )
    note = (
        r"$f$ held-out tokens/molecule (95\% bootstrap CI in brackets); "
        r"$\tfrac{g}{t}$ glyphs/token (higher $=$ coarser); $|\Delta f|$, "
        r"$\mathrm{rel}|\Delta f|$ cross-arm gaps (Eq.~\ref{eq:fertility}). "
        r"Tinted bottom block: 0-merge atomic baseline ($g/t{=}1.00$)."
    )
    return _table_float(
        caption="Per-condition absolute fertility and compression ratio.",
        label="tab:results-fertility",
        colspec="l r l r r r r r r",
        header=header,
        body=body,
        note=note,
        tabcolsep="3.2pt",
    )


def render_nestedness(
    rows: Sequence[extract.NestednessRow],
    *,
    atomic: dict[str, dict] | None = None,
) -> str:
    """Render the per-condition boundary-nestedness table (Nestedness)."""
    header = (
        r"& & & & & & & \multicolumn{3}{c}{Conflict $\mathrm{cut}^{c}$} \\"
        "\n    "
        r"\cmidrule(lr){8-10}"
        "\n    "
        r"Corpus & $V$ & Bnd & $J_{\partial}$ & conflict & nest & nested & "
        r"het & uns & sat"
    )

    def _row(r: extract.NestednessRow, corpus_cell: str, vocab_cell: str) -> str:
        return (
            f"{corpus_cell} & {vocab_cell} & {r.boundary.upper()} & "
            f"{_f(r.boundary_jaccard)} & {_f(r.conflict_rate, 4)} & "
            f"{_f(r.nest_rate)} & {_f(r.nested_molecule_fraction)} & "
            f"{_f(r.cut_rate_heteroatom)} & {_f(r.cut_rate_unsat_c)} & "
            f"{_f(r.cut_rate_sat_c)} \\\\"
        )

    body = _corpus_vocab_multirow_body(rows, _row)
    if atomic:
        body.append(r"\midrule")
        body.append(
            _tinted_span(
                10, r"\emph{0-merge atomic control vs.\ BPE ($V{=}1024$, NMB)}"
            )
        )
        for corpus in ("pubchem", "zinc22", "coconut", "real_space"):
            c = atomic.get(corpus)
            if c is None:
                continue
            n = c["nestedness_vs_bpe_v1024_nmb"]
            body.append(
                _tinted_row(
                    [
                        _corpus(corpus),
                        "165",
                        "NMB",
                        _f(n["boundary_jaccard"]),
                        _f(n["conflict_rate"], 4),
                        _f(n["nest_rate"]),
                        _f(n["nested_molecule_fraction"]),
                        "---",
                        "---",
                        "---",
                    ]
                )
            )
    note = (
        r"Inter-glyph cut alignment (\S\ref{ssec:measurements}): "
        r"$J_{\partial}$ boundary Jaccard over cuts; \emph{nest} share where "
        r"UL cuts and BPE merges; \emph{conflict} share where BPE cuts and UL "
        r"merges; \emph{nested} zero-conflict molecule fraction; "
        r"$\mathrm{cut}^{c}$ conflict rate by piece class (heteroatom, "
        r"unsaturated C, saturated C). Tinted block: atomic control; "
        r"--- $=$ not emitted."
    )
    return _table_float(
        caption="Per-condition cross-arm boundary nestedness.",
        label="tab:results-nestedness",
        colspec="l r l r r r r r r r",
        header=header,
        body=body,
        note=note,
    )


def render_closure(rows: Sequence[extract.ClosureRow]) -> str:
    """Render the per-condition compositional-closure table (Closure)."""
    header = (
        r"& & & \multicolumn{2}{c}{$c_{\mathrm{bin}}$} & & "
        r"\multicolumn{2}{c}{$c_{\mathrm{full}}$} \\"
        "\n    "
        r"\cmidrule(lr){4-5}\cmidrule(lr){7-8}"
        "\n    "
        r"Corpus & $V$ & Bnd & BPE & UL & $c_{\mathrm{orph}}^{\mathrm{UL}}$ & BPE & UL"
    )

    def _row(r: extract.ClosureRow, corpus_cell: str, vocab_cell: str) -> str:
        return (
            f"{corpus_cell} & {vocab_cell} & {r.boundary.upper()} & "
            f"{_f(r.bpe_c_bin)} & {_f(r.ul_c_bin)} & {_f(r.ul_c_orph)} & "
            f"{_f(r.bpe_c_full)} & {_f(r.ul_c_full)} \\\\"
        )

    body = _corpus_vocab_multirow_body(rows, _row)
    note = (
        r"Exact-set vocabulary closure (\S\ref{ssec:sensitivity}, no CI): "
        r"$c_{\mathrm{bin}}$ binary-split closure "
        r"($c_{\mathrm{bin}}^{\mathrm{BPE}}{=}1$, "
        r"$c_{\mathrm{orph}}^{\mathrm{BPE}}{=}0$ by construction); "
        r"$c_{\mathrm{orph}}^{\mathrm{UL}}$ length-$\ge 3$ Unigram-LM pieces "
        r"with no $\ge 2$-glyph sub-piece in vocabulary; $c_{\mathrm{full}}$ "
        r"full-substring closure."
    )
    return _table_float(
        caption="Per-condition compositional closure.",
        label="tab:results-closure",
        colspec="l r l r r r r r",
        header=header,
        body=body,
        note=note,
    )


def render_fg_alignment(rows: Sequence[extract.FgAlignmentRow]) -> str:
    """Render the per-condition functional-bond-locality table (FG-alignment)."""
    header = (
        r"& & & \multicolumn{2}{c}{$\ell$} & & "
        r"\multicolumn{2}{c}{$\ell_{\mathrm{C{=}O}}$} \\"
        "\n    "
        r"\cmidrule(lr){4-5}\cmidrule(lr){7-8}"
        "\n    "
        r"Corpus & $V$ & Bnd & BPE & UL & $\Delta\ell$ & BPE & UL"
    )

    def _row(r: extract.FgAlignmentRow, corpus_cell: str, vocab_cell: str) -> str:
        return (
            f"{corpus_cell} & {vocab_cell} & {r.boundary.upper()} & "
            f"{_f(r.bpe_locality)} & {_f(r.ul_locality)} & {_sf(r.delta_locality)} & "
            f"{_f(r.bpe_carbonyl)} & {_f(r.ul_carbonyl)} \\\\"
        )

    body = _corpus_vocab_multirow_body(rows, _row)
    note = (
        r"Held-out multiply-bonded heteroatom bonds (\texttt{=O}, "
        r"\texttt{\#N}, \texttt{=N}, \texttt{=S}, etc.) kept inside one token "
        r"(\S\ref{ssec:sensitivity}); $\Delta\ell = \ell^{\mathrm{BPE}} - "
        r"\ell^{\mathrm{UL}}$; $\ell_{\mathrm{C{=}O}}$ isolates carbonyls. "
        r"Atomic baseline $\ell{=}0.000$ on COCONUT; 95\% CIs in deposit."
    )
    return _table_float(
        caption="Per-condition functional-bond locality.",
        label="tab:results-fg-alignment",
        colspec="l r l r r r r r",
        header=header,
        body=body,
        note=note,
    )


def render_noncanon(
    rows: Sequence[extract.NoncanonRow],
    *,
    atomic: dict[str, dict] | None = None,
) -> str:
    """Render the per-condition non-canonicity-robustness table (Non-canonicity)."""
    header = (
        r"& & & \multicolumn{2}{c}{Randomized} & \multicolumn{2}{c}{Kekul\'e} & "
        r"\multicolumn{2}{c}{Explicit-H} & \multicolumn{2}{c}{OpenBabel} & "
        r"\multicolumn{2}{c}{Fertility gap} \\" + "\n"
        r"    \cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}"
        r"\cmidrule(lr){10-11}\cmidrule(lr){12-13}" + "\n"
        r"    Corpus & $V$ & Bnd & $b^{\mathrm{BPE}}$ & $b^{\mathrm{UL}}$ & "
        r"$b^{\mathrm{BPE}}$ & $b^{\mathrm{UL}}$ & "
        r"$b^{\mathrm{BPE}}$ & $b^{\mathrm{UL}}$ & "
        r"$b^{\mathrm{BPE}}$ & $b^{\mathrm{UL}}$ & $g_{\mathrm{c}}$ & $g_{\mathrm{r}}$"
    )

    def _row(r: extract.NoncanonRow, corpus_cell: str, vocab_cell: str) -> str:
        return (
            f"{corpus_cell} & {vocab_cell} & {r.boundary.upper()} & "
            f"{_f(r.bpe_random)} & {_f(r.ul_random)} & {_f(r.bpe_kekule)} & "
            f"{_f(r.ul_kekule)} & {_f(r.bpe_explicit_h)} & {_f(r.ul_explicit_h)} & "
            f"{_f(r.bpe_obcanon)} & {_f(r.ul_obcanon)} & "
            f"{_pct(r.gap_canon)} & {_pct(r.gap_rand)} \\\\"
        )

    body = _corpus_vocab_multirow_body(rows, _row)
    if atomic:
        body.append(r"\midrule")
        body.append(
            _tinted_span(13, r"\emph{0-merge atomic baseline ($V{=}165$, single arm)}")
        )
        for corpus in ("pubchem", "zinc22", "coconut", "real_space"):
            c = atomic.get(corpus)
            if c is None:
                continue
            ax = c["noncanon"]["axes"]
            body.append(
                _tinted_row(
                    [
                        _corpus(corpus),
                        "165",
                        "---",
                        _f(ax["random"]["bag_instab"]),
                        "---",
                        _f(ax["kekule"]["bag_instab"]),
                        "---",
                        _f(ax["explicitH"]["bag_instab"]),
                        "---",
                        _f(ax["obcanon"]["bag_instab"]),
                        "---",
                        "---",
                        "---",
                    ]
                )
            )
    note = (
        r"Bag-instability $b$ (mean $1-$ multiset Jaccard vs.\ canonical, "
        r"$10$K seeded reservoir subsample; \S\ref{ssec:sensitivity}) under "
        r"Randomized \citep{aruspous2019randomized-smiles}, Kekul\'e, "
        r"Explicit-H \citep{ganeeva2025chemllm-robustness}, and OpenBabel "
        r"\citep{oboyle2011openbabel} rewrites; $g_{\mathrm{c}}$, "
        r"$g_{\mathrm{r}}$ are canonical and randomized $\mathrm{rel}|\Delta f|$. "
        r"Tinted block: atomic baseline; 95\% CIs in deposit."
    )
    return _table_float(
        caption="Per-condition within-arm robustness to non-canonical SMILES.",
        label="tab:results-noncanon",
        colspec="l r l r r r r r r r r r r",
        header=header,
        body=body,
        note=note,
        tabcolsep="3.0pt",
    )


def render_distribution(
    rows: Sequence[extract.DistributionRow],
    *,
    realized_map: dict[tuple[str, int, str], dict] | None = None,
) -> str:
    """Render the per-condition token-distribution intrinsics table (Distribution)."""
    has_real = bool(realized_map)
    if has_real:
        header = (
            r"& & & \multicolumn{2}{c}{$D$} & \multicolumn{2}{c}{$\eta$} & "
            r"\multicolumn{2}{c}{$R$} & \\"
            "\n    "
            r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}"
            "\n    "
            r"Corpus & $V$ & Bnd & BPE & UL & BPE & UL & BPE & UL & "
            r"$|\Delta D|_{\mathrm{real}}$"
        )
    else:
        header = (
            r"& & & \multicolumn{2}{c}{$D$} & \multicolumn{2}{c}{$\eta$} & "
            r"\multicolumn{2}{c}{$R$} \\"
            "\n    "
            r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}"
            "\n    "
            r"Corpus & $V$ & Bnd & BPE & UL & BPE & UL & BPE & UL"
        )

    def _row(r: extract.DistributionRow, corpus_cell: str, vocab_cell: str) -> str:
        db = _mean_ci(r.bpe_d, r.bpe_d_ci, decimals=3, compact=True)
        du = _mean_ci(r.unigram_d, r.unigram_d_ci, decimals=3, compact=True)
        eb = _mean_ci(r.bpe_eta, r.bpe_eta_ci, decimals=3, compact=True)
        eu = _mean_ci(r.unigram_eta, r.unigram_eta_ci, decimals=3, compact=True)
        rb = _mean_ci(r.bpe_renyi, r.bpe_renyi_ci, decimals=3, compact=True)
        ru = _mean_ci(r.unigram_renyi, r.unigram_renyi_ci, decimals=3, compact=True)
        base = (
            f"{corpus_cell} & {vocab_cell} & {r.boundary.upper()} & "
            f"{db} & {du} & {eb} & {eu} & {rb} & {ru}"
        )
        if has_real and realized_map is not None:
            rec = realized_map.get((r.corpus, r.vocab_size, r.boundary))
            val = _f(rec["abs_delta_d_realized"], 4) if rec else _NA
            return f"{base} & {val} \\\\"
        return f"{base} \\\\"

    body = _corpus_vocab_multirow_body(rows, _row)
    note = (
        r"Held-out token-frequency metrics with 95\% bootstrap CIs "
        r"(\S\ref{ssec:measurements}): imbalance $D$ (Eq.~\ref{eq:imbalance}; "
        r"$0$ uniform, $1$ concentrated), normalized Shannon entropy $\eta$, "
        r"R\'enyi efficiency $R$ ($\alpha{=}2.5$)."
    )
    if has_real:
        note += (
            r" $|\Delta D|_{\mathrm{real}}$ normalizes by realized "
            r"$|\mathcal{V}_a|$ (shift $\le 0.0010$ vs.\ "
            r"Table~\ref{tab:results-seven})."
        )
    colspec = "l r l r r r r r r r" if has_real else "l r l r r r r r r"
    return _table_float(
        caption="Per-condition token-distribution intrinsics "
        "(imbalance, entropy, R\\'enyi efficiency).",
        label="tab:results-distribution",
        colspec=colspec,
        header=header,
        body=body,
        note=note,
        font_size=r"\scriptsize",
        tabcolsep="1.8pt",
    )


def render_absorption(
    rows: Sequence[extract.AbsorptionRow],
    *,
    atomic: dict[str, dict] | None = None,
) -> str:
    """Render the per-condition whole-pretoken absorption table (Absorption)."""
    header = (
        r"& & & \multicolumn{2}{c}{abs} & \\"
        "\n    "
        r"\cmidrule(lr){4-5}"
        "\n    "
        r"Corpus & $V$ & Bnd & BPE & UL & $\Delta$abs"
    )

    def _row(r: extract.AbsorptionRow, corpus_cell: str, vocab_cell: str) -> str:
        ab = _mean_ci(r.bpe_absorbed, r.bpe_absorbed_ci, decimals=3)
        au = _mean_ci(r.unigram_absorbed, r.unigram_absorbed_ci, decimals=3)
        return (
            f"{corpus_cell} & {vocab_cell} & {r.boundary.upper()} & "
            f"{ab} & {au} & {_sf(r.delta_absorbed)} \\\\"
        )

    body = _corpus_vocab_multirow_body(rows, _row)
    if atomic:
        body.append(r"\midrule")
        body.append(
            _tinted_span(6, r"\emph{0-merge atomic baseline ($V{=}165$, single arm)}")
        )
        for corpus in ("pubchem", "zinc22", "coconut", "real_space"):
            c = atomic.get(corpus)
            if c is None:
                continue
            ab = c["absorption"]
            a_str = _mean_ci(
                ab["nmb_absorbed_fraction"],
                tuple(ab["nmb_absorbed_ci"]),
                decimals=3,
            )
            body.append(
                _tinted_row([_corpus(corpus), "165", "---", a_str, "---", "---"])
            )
    note = (
        r"Held-out fraction of pretokens emitted as one token "
        r"\citep{reddy2025diminishing-tokenization} with 95\% bootstrap CIs; "
        r"$\Delta\text{abs} = \text{BPE} - \text{UL}$. Tinted block: 0-merge "
        r"atomic baseline."
    )
    return _table_float(
        caption="Per-condition whole-pretoken absorption.",
        label="tab:results-absorption",
        colspec="l r l r r r",
        header=header,
        body=body,
        note=note,
    )


def render_deadzone_nsweep(rows: Sequence[extract.DeadzoneNSweepRow]) -> str:
    """Render the per-arm rare-token clearance n-sweep table (Deadzone)."""
    ns = (50, 100, 200)
    span = " & ".join(rf"\multicolumn{{2}}{{c}}{{$c_{{{n}}}$}}" for n in ns)
    # Two body columns per n (BPE, UL), starting at column 4.
    rules = "".join(
        rf"\cmidrule(lr){{{4 + 2 * i}-{5 + 2 * i}}}" for i in range(len(ns))
    )
    subheads = " & ".join("BPE & UL" for _ in ns)
    header = (
        rf"& & & {span} \\"
        "\n    "
        f"{rules}"
        "\n    "
        rf"Corpus & $V$ & Bnd & {subheads}"
    )

    def _row(r: extract.DeadzoneNSweepRow, corpus_cell: str, vocab_cell: str) -> str:
        cells = " & ".join(
            f"{_f(r.bpe_c.get(n))} & {_f(r.unigram_c.get(n))}" for n in ns
        )
        bnd_cell = (
            rf"{r.boundary.upper()}$^{{\dagger}}$"
            if r.any_arm_unsafe
            else r.boundary.upper()
        )
        coords = f"{corpus_cell} & {vocab_cell} & {bnd_cell}"
        return f"{coords} & {cells} \\\\"

    body = _corpus_vocab_multirow_body(rows, _row)
    note = (
        r"Fraction $c_n$ of learned pieces firing $\ge n$ times in training "
        r"\citep{gowda2020optimal-vocab-nmt}; $F_{p,n}$ tests $c_n \ge p$ "
        r"($c_{100}$ at $p{=}0.95$ is headline $F_{95\%,100}$; "
        r"$\Delta c_{100}$ in Table~\ref{tab:results-seven}). "
        r"$\dagger$~at least one arm below $0.95$ at $c_{100}$ ($F_{95\%,100}$)."
    )
    return _table_float(
        caption="Per-condition rare-token clearance $c_n$.",
        label="tab:results-nsweep",
        colspec="l r l r r r r r r",
        header=header,
        body=body,
        note=note,
    )


def render_realized_vocab(rows: Sequence[extract.JaccardRow]) -> str:
    """Render the per-arm realized multi-glyph vocabulary table (Jaccard).

    A spanning header groups the two per-arm counts under
    $|\\mathcal{V}^{\\mathrm{multi}}|$ with the derived UL/BPE ratio standing
    outside the span; the corpus label prints once per block, ruled apart,
    matching the sibling Jaccard table.
    """
    header = (
        r"& & & \multicolumn{2}{c}{$|\mathcal{V}^{\mathrm{multi}}|$} & \\"
        "\n    "
        r"\cmidrule(lr){4-5}"
        "\n    "
        r"Corpus & $V$ & Bnd & BPE & UL & UL/BPE"
    )

    def _int(value: int | None) -> str:
        return _count(value)

    def _ratio(r: extract.JaccardRow) -> str:
        if (
            r.bpe_n_multi is not None
            and r.unigram_n_multi is not None
            and r.bpe_n_multi != 0
        ):
            return f"{r.unigram_n_multi / r.bpe_n_multi:.2f}"
        return "---"

    def _row(r: extract.JaccardRow, corpus_cell: str, vocab_cell: str) -> str:
        return (
            f"{corpus_cell} & {vocab_cell} & {r.boundary.upper()} & "
            f"{_int(r.bpe_n_multi)} & {_int(r.unigram_n_multi)} & {_ratio(r)} \\\\"
        )

    body = _corpus_vocab_multirow_body(rows, _row)
    note = (
        r"Learned multi-glyph pieces excluding the $165$-token base ($158$ "
        r"glyphs $+$ $7$ specials). Unigram-LM adds exactly $V{-}159$ pieces; "
        r"BPE adds $+1/+2/+3$ where aliphatic+aromatic merges (\texttt{Cn}, "
        r"\texttt{Sc}, \texttt{Sn}) overwrite keys in the trainer's temporary "
        r"stopping map with no chemical aliasing (\S\ref{ssec:training})."
    )
    return _table_float(
        caption="Realized multi-glyph counts.",
        label="tab:results-realized-vocab",
        colspec="l r l r r r",
        header=header,
        body=body,
        note=note,
    )


_TEXTTT_ESCAPE = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "&": r"\&",
    "#": r"\#",
    "%": r"\%",
    "_": r"\_",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def _texttt(s: str) -> str:
    """Escape a string for use inside ``\\texttt{...}``."""
    return "".join(_TEXTTT_ESCAPE.get(c, c) for c in s)


# The multi-glyph split and shared-core tables list every learned piece per class
# (80--190 surfaces); rendered in full they are 10--19 KB data dumps. Abridge long
# classes to a head and a tail so both the shortest and longest pieces survive
# (pieces are ordered by glyph count, so a head-only cut would hide the long
# heteroatom/homopolymer chains the prose draws on); the complete lists live in
# the data deposit.
_PIECE_EXCERPT_HEAD = 14
_PIECE_EXCERPT_TAIL = 4
_PIECE_EXCERPT_CAP = _PIECE_EXCERPT_HEAD + _PIECE_EXCERPT_TAIL


def _excerpt_pieces(surfaces: Sequence[str], render: Callable[[str], str]) -> str:
    """Render a comma-separated piece list, abridging classes past the cap.

    Lists no longer than :data:`_PIECE_EXCERPT_CAP` render in full. Longer lists
    show the first :data:`_PIECE_EXCERPT_HEAD` and last :data:`_PIECE_EXCERPT_TAIL`
    pieces with an inline ``(N more)`` ellipsis. ``render`` applies the per-table
    greying/dagger markup to each surface.
    """
    if len(surfaces) <= _PIECE_EXCERPT_CAP:
        return ", ".join(render(s) for s in surfaces)
    head = ", ".join(render(s) for s in surfaces[:_PIECE_EXCERPT_HEAD])
    tail = ", ".join(render(s) for s in surfaces[-_PIECE_EXCERPT_TAIL:])
    omitted = len(surfaces) - _PIECE_EXCERPT_CAP
    return rf"{head}, \textellipsis~({omitted} more), {tail}"


def render_base_glyphs(
    groups: Sequence[tuple[str, Sequence[str]]],
    *,
    n_glyphs: int,
    n_specials: int,
) -> str:
    """Render the full base-glyph inventory (appendix), grouped by OpenSMILES role.

    ``groups`` is an ordered sequence of ``(group_label, tokens)`` pairs that
    together partition the $165$-token base; ``n_glyphs`` / ``n_specials`` are the
    chemistry-grammatical and special-token counts reported in the caption.
    """
    total = n_glyphs + n_specials
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \begin{threeparttable}",
        rf"  \caption{{Complete Smirk base: {total}-token OpenSMILES alphabet "
        rf"({n_glyphs} glyphs, {n_specials} specials) by role.}}",
        r"  \label{tab:base-glyphs}",
        r"  \footnotesize",
        r"  \renewcommand{\arraystretch}{1.10}",
        r"  \begin{tabular}{@{}p{0.27\linewidth} p{0.68\linewidth}@{}}",
        r"    \toprule",
        r"    Group & Glyphs \\",
        r"    \midrule",
    ]
    for i, (label, toks) in enumerate(groups):
        if i:
            lines.append(r"    \addlinespace[3pt]")
        glyphs = ", ".join(rf"\texttt{{{_texttt(t)}}}" for t in toks)
        lines.append(rf"    {label} ({len(toks)}) & {glyphs} \\")
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \begin{tablenotes}[flushleft]",
        r"    \scriptsize\color{tblnote}\setlength{\itemsep}{1pt}",
        r"    \item \emph{Notes.} Any OpenSMILES-conformant string decomposes "
        r"with no \texttt{[UNK]}; inside brackets \texttt{+}/\texttt{-} mark "
        r"charge, and \texttt{-} is also single bond.",
        r"  \end{tablenotes}",
        r"  \end{threeparttable}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def render_multiglyph_split(
    blocks: Sequence[tuple[str, float, Sequence[tuple[str, Sequence[str]]]]],
    *,
    corpus_label: str,
    vocab_size: int,
    boundary_robust: Sequence[str] = (),
) -> str:
    """Render the three-way learned-piece split as one joint table float.

    Each block is ``(boundary_label, jaccard, buckets)`` where ``buckets`` is an
    ordered sequence of ``(membership_label, surfaces)`` pairs (shared / BPE-only
    / Unigram-LM-only) and ``surfaces`` are pre-ordered glyph surfaces. Both
    boundary policies share one caption and one label (``tab:multiglyph-v256``),
    each rendered as a rule-separated block whose header carries its policy name
    and overlap $J$.

    ``boundary_robust`` is the set of surfaces selected under *both* boundary
    policies; these are rendered in grey so policy-invariant pieces stand apart
    from the policy-specific ones (shown plain).
    """
    robust = frozenset(boundary_robust)

    def _piece(surface: str) -> str:
        body = rf"\texttt{{{_texttt(surface)}}}"
        if surface in robust:
            body = rf"\bndtok{{{body}}}"
        return body

    caption = (
        rf"Learned multi-glyph pieces for the {corpus_label} "
        rf"$V{{=}}{vocab_size}$ matched pair, split three ways by "
        r"cross-algorithm membership."
    )
    note = (
        r"Concatenated glyph surfaces ordered by length then alphabetically; "
        r"pieces selected under both policies are \bndtok{grayed}. Classes "
        rf"$>{_PIECE_EXCERPT_CAP}$ pieces show the first {_PIECE_EXCERPT_HEAD} "
        rf"and last {_PIECE_EXCERPT_TAIL} (parenthetical $=$ total; full lists "
        r"in deposit)."
    )
    lines = [
        r"\providecommand{\bndtok}[1]{\textcolor{black!50}{#1}}",
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \begin{threeparttable}",
        rf"  \caption{{{caption}}}",
        r"  \label{tab:multiglyph-v256}",
        r"  \footnotesize",
        r"  \renewcommand{\arraystretch}{1.08}",
        r"  \begin{tabular}{@{}l p{0.78\linewidth}@{}}",
        r"    \toprule",
        r"    Membership & Pieces \\",
    ]
    for boundary_label, jaccard, buckets in blocks:
        lines.append(r"    \midrule")
        lines.append(
            rf"    \multicolumn{{2}}{{@{{}}l}}{{\emph{{{boundary_label}}}, "
            rf"overlap $J{{=}}{jaccard:.3f}$}} \\"
        )
        for i, (name, surfaces) in enumerate(buckets):
            gap = r"    \addlinespace[2pt]" if i == 0 else r"    \addlinespace[3pt]"
            lines.append(gap)
            pieces = _excerpt_pieces(surfaces, _piece)
            lines.append(rf"    {name} ({len(surfaces)}) & {pieces} \\")
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \begin{tablenotes}[flushleft]",
        r"    \scriptsize\color{tblnote}\setlength{\itemsep}{1pt}",
        rf"    \item \emph{{Notes.}} {note}",
        r"  \end{tablenotes}",
        r"  \end{threeparttable}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def render_shared_core_growth(
    blocks: Sequence[tuple[str, Sequence[tuple[str, Sequence[str]]]]],
    *,
    corpus_label: str,
    trend_summary: str,
    cross_boundary: Sequence[str] = (),
) -> str:
    """Render the nested BPE-cap-Unigram shared core as one joint table float.

    Each block is ``(boundary_label, layers)`` where ``layers`` is an ordered
    sequence of ``(layer_label, surfaces)`` pairs giving the pieces *newly*
    shared at each $V$ (the core is nested, so the cumulative core at a given
    $V$ is that layer plus all above). Both boundary policies share one caption
    and one label (``tab:shared-core-growth``), each a rule-separated block under
    a policy header; ``trend_summary`` states the per-policy cumulative sizes and
    overlaps in the caption.

    ``cross_boundary`` is the set of surfaces present in *both* boundaries' shared
    cores; these are greyed so the cross-boundary-robust core stands apart from
    the boundary-specific shared pieces (shown plain).
    """
    cross = frozenset(cross_boundary)

    def _piece(surface: str) -> str:
        body = rf"\texttt{{{_texttt(surface)}}}"
        return rf"\bndtok{{{body}}}" if surface in cross else body

    caption = (
        rf"Growth of the BPE\,$\cap$\,Unigram-LM shared core for the "
        rf"{corpus_label} matched pair across $V \in \{{256, 512, 1024, 2048\}}$."
    )
    note = (
        r"Core is strictly nested: each row lists pieces newly shared at that "
        rf"$V$. {trend_summary} Cross-boundary shared pieces are "
        r"\bndtok{grayed}; ordered by length then alphabetically; layers "
        rf"$>{_PIECE_EXCERPT_CAP}$ show first {_PIECE_EXCERPT_HEAD} and last "
        rf"{_PIECE_EXCERPT_TAIL} (full lists in deposit)."
    )
    lines = [
        r"\providecommand{\bndtok}[1]{\textcolor{black!50}{#1}}",
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \begin{threeparttable}",
        rf"  \caption{{{caption}}}",
        r"  \label{tab:shared-core-growth}",
        r"  \footnotesize",
        r"  \renewcommand{\arraystretch}{1.08}",
        r"  \begin{tabular}{@{}l p{0.79\linewidth}@{}}",
        r"    \toprule",
        r"    Entered at & Newly shared pieces \\",
    ]
    for boundary_label, layers in blocks:
        lines.append(r"    \midrule")
        lines.append(
            rf"    \multicolumn{{2}}{{@{{}}l}}{{\emph{{{boundary_label}}}}} \\"
        )
        for i, (name, surfaces) in enumerate(layers):
            gap = r"    \addlinespace[2pt]" if i == 0 else r"    \addlinespace[3pt]"
            lines.append(gap)
            pieces = _excerpt_pieces(surfaces, _piece)
            lines.append(rf"    {name} ({len(surfaces)}) & {pieces} \\")
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \begin{tablenotes}[flushleft]",
        r"    \scriptsize\color{tblnote}\setlength{\itemsep}{1pt}",
        rf"    \item \emph{{Notes.}} {note}",
        r"  \end{tablenotes}",
        r"  \end{threeparttable}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def render_arm_exclusive(
    blocks: Sequence[
        tuple[str, Sequence[tuple[int, int, int, float, float, int, int]]]
    ],
    *,
    corpus_label: str,
) -> str:
    """Render arm-exclusive (BPE-only / Unigram-LM-only) statistics across $V$.

    Each block is ``(boundary_label, rows)`` where each row is
    ``(V, n_bpe_only, n_ul_only, mean_len_bpe, mean_len_ul, max_len_bpe,
    max_len_ul)`` (glyph-length means/maxes over the arm-exclusive multi-glyph
    pieces). Label is ``tab:arm-exclusive``.
    """
    caption = rf"Arm-exclusive multi-glyph sets on {corpus_label} across $V$."
    note = (
        r"Counts and glyph lengths of pieces unique to one arm. "
        r"Unigram-LM (UL) caps at $16$ glyphs "
        r"(Table~\ref{tab:hyperparams}); BPE is uncapped."
    )
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \begin{threeparttable}",
        rf"  \caption{{{caption}}}",
        r"  \label{tab:arm-exclusive}",
        r"  \footnotesize",
        r"  \renewcommand{\arraystretch}{1.08}",
        r"  \begin{tabular}{@{}r r r r r r r@{}}",
        r"    \toprule",
        r"    & \multicolumn{2}{c}{Exclusive pieces} "
        r"& \multicolumn{2}{c}{Mean glyph len.} "
        r"& \multicolumn{2}{c}{Max glyph len.} \\",
        r"    \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"    $V$ & BPE & UL & BPE & UL & BPE & UL \\",
        r"    \midrule",
    ]
    for i, (boundary_label, rows) in enumerate(blocks):
        if i:
            lines.append(r"    \addlinespace[2pt]")
        lines.append(
            rf"    \multicolumn{{7}}{{@{{}}l}}{{\emph{{{boundary_label}}}}} \\"
        )
        for v, n_bpe, n_ul, m_bpe, m_ul, x_bpe, x_ul in rows:
            lines.append(
                rf"    {v} & {_count(n_bpe)} & {_count(n_ul)} & {m_bpe:.1f} "
                rf"& {m_ul:.1f} & {x_bpe} & {x_ul} \\"
            )
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \begin{tablenotes}[flushleft]",
        r"    \scriptsize\color{tblnote}\setlength{\itemsep}{1pt}",
        rf"    \item \emph{{Notes.}} {note}",
        r"  \end{tablenotes}",
        r"  \end{threeparttable}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def render_corpus_contrast(
    blocks: Sequence[
        tuple[
            str,
            Sequence[
                tuple[
                    int,
                    int,
                    int | None,
                    int | None,
                    int | None,
                    int | None,
                    float | None,
                ]
            ],
        ]
    ],
    *,
    corpus_label: str,
    label: str,
    single_arm_note: bool = False,
) -> str:
    """Render a per-$V$ vocabulary-size / cross-arm-split contrast for one corpus.

    Each block is ``(boundary_label, rows)`` where each row is
    ``(V, n_bpe, n_ul, n_shared, n_bpe_only, n_ul_only, jaccard)``. A row whose
    ``n_ul`` is ``None`` is single-arm (the Unigram arm untrained at that $V$): its
    cross-arm columns render ``---`` and its $V$ carries a dagger. The caption is
    factual; the corpus-specific narrative lives in the surrounding prose. Set
    ``single_arm_note`` to append the dagger explanation when any row is single-arm.
    """

    def _i(x: int | None) -> str:
        return _count(x)

    def _jj(x: float | None) -> str:
        return _NA if x is None else f"{x:.3f}"

    caption = rf"Multi-glyph split and $J$, {corpus_label} across $V$."
    note = (
        r"Each arm's multi-glyph vocabulary size, the three-way split "
        r"(shared / BPE-only / Unigram-LM-only), and overlap $J$ (UL $=$ Unigram-LM)."
    )
    if single_arm_note:
        note += (
            r" $\dagger$~single-arm: the Unigram-LM arm is embedding-tail-unsafe "
            r"at this $V$ and was left untrained (\S\ref{sec:results})."
        )
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \begin{threeparttable}",
        rf"  \caption{{{caption}}}",
        rf"  \label{{{label}}}",
        r"  \footnotesize",
        r"  \renewcommand{\arraystretch}{1.08}",
        r"  \begin{tabular}{@{}r r r r r r r@{}}",
        r"    \toprule",
        r"    & \multicolumn{2}{c}{Multi-glyph vocab.} "
        r"& \multicolumn{3}{c}{Cross-arm split} & \\",
        r"    \cmidrule(lr){2-3}\cmidrule(lr){4-6}",
        r"    $V$ & BPE & UL & Shared & BPE-only & UL-only & $J$ \\",
        r"    \midrule",
    ]
    for i, (boundary_label, rows) in enumerate(blocks):
        if i:
            lines.append(r"    \addlinespace[2pt]")
        lines.append(
            rf"    \multicolumn{{7}}{{@{{}}l}}{{\emph{{{boundary_label}}}}} \\"
        )
        for v, n_bpe, n_ul, n_shared, n_bpe_only, n_ul_only, jaccard in rows:
            vcell = rf"{v}$^{{\dagger}}$" if n_ul is None else str(v)
            lines.append(
                rf"    {vcell} & {_count(n_bpe)} & {_i(n_ul)} & {_i(n_shared)} & "
                rf"{_i(n_bpe_only)} & {_i(n_ul_only)} & {_jj(jaccard)} \\"
            )
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \begin{tablenotes}[flushleft]",
        r"    \scriptsize\color{tblnote}\setlength{\itemsep}{1pt}",
        rf"    \item \emph{{Notes.}} {note}",
        r"  \end{tablenotes}",
        r"  \end{threeparttable}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def render_composition(
    blocks: Sequence[tuple[str, Sequence[tuple[str, int, tuple[int, int, int, int]]]]],
    *,
    vocab_size: int,
    boundary_abbr: str,
) -> str:
    """Render the substructure composition of each cross-arm bucket, by corpus.

    Each block is ``(corpus_label, rows)`` where each row is
    ``(bucket_label, n, (pct_satC, pct_unsatC, pct_aromatic, pct_heteroatom))`` --
    integer percentages within that bucket. Label is ``tab:composition``.
    """
    caption = (
        rf"Cross-arm substructure composition "
        rf"($V{{=}}{vocab_size}$, {boundary_abbr})."
    )
    note = (
        r"Priority partition: aromatic $>$ aliphatic heteroatom $>$ "
        r"unsaturated C $>$ saturated C (row percentages; bracket-delimited "
        r"pieces containing \texttt{[} or \texttt{]} occur only under MB)."
    )
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \begin{threeparttable}",
        rf"  \caption{{{caption}}}",
        r"  \label{tab:composition}",
        r"  \footnotesize",
        r"  \renewcommand{\arraystretch}{1.08}",
        r"  \begin{tabular}{@{}l r r r r r@{}}",
        r"    \toprule",
        r"    Set & $n$ & Sat.\,C & Unsat.\,C & Aromatic & Heteroatom \\",
        r"    \midrule",
    ]
    for i, (corpus_label, rows) in enumerate(blocks):
        if i:
            lines.append(r"    \addlinespace[2pt]")
        lines.append(rf"    \multicolumn{{6}}{{@{{}}l}}{{\emph{{{corpus_label}}}}} \\")
        for bucket_label, n, (p_sat, p_unsat, p_arom, p_het) in rows:
            lines.append(
                rf"    {bucket_label} & {n} & {p_sat}\% & {p_unsat}\% & "
                rf"{p_arom}\% & {p_het}\% \\"
            )
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \begin{tablenotes}[flushleft]",
        r"    \scriptsize\color{tblnote}\setlength{\itemsep}{1pt}",
        rf"    \item \emph{{Notes.}} {note}",
        r"  \end{tablenotes}",
        r"  \end{threeparttable}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def _joined(values: Sequence[float], decimals: int = 3) -> str:
    return " / ".join(f"{v:.{decimals}f}" for v in values) if values else _NA


def _redraw_rows(redraws: Sequence[extract.RedrawSpread]) -> list[str]:
    rows: list[str] = []
    for i, r in enumerate(redraws):
        lo, hi = min(r.clearances), max(r.clearances)
        value = f"{lo:.3f}" if lo == hi else f"{lo:.3f}--{hi:.3f}"
        # Print the probe label once; blank it on continuation rows so the
        # redraw rows read as one probe, matching the per-condition tables.
        label = "Subsample redraw" if i == 0 else ""
        rows.append(
            rf"{label} & {_corpus(r.corpus)} $V{{=}}512$ NMB "
            rf"($\times${len(r.clearances)}) & UL $c_{{100}}$ & {value} & "
            rf"spread {r.spread:.3f} \\"
        )
    if not rows:
        rows.append(rf"Subsample redraw & {_NA} & UL $c_{{100}}$ & {_NA} & {_NA} \\")
    return rows


def render_robustness_extras(extras: extract.RobustnessExtras) -> str:
    """Render the compact robustness-extras summary (results subsection)."""
    header = r"Probe & Setting & Metric & Value & Reading"

    sweep_clearances = [p.unigram_clearance for p in extras.size_sweep]
    sweep_value = _joined(sweep_clearances)
    monotone = len(sweep_clearances) >= 2 and all(
        a < b for a, b in pairwise(sweep_clearances)
    )
    all_safe = bool(sweep_clearances) and all(c == 1.0 for c in sweep_clearances)
    if all_safe:
        sweep_reading = "all safe (1.000)"
    elif monotone:
        sweep_reading = r"$\uparrow$ with size"
    else:
        sweep_reading = _NA

    seed_inert = (
        extras.seed_cap_jaccard == 1.0 and extras.seed_cap_symmetric_difference == 0
    )
    if seed_inert:
        seed_reading = "inert"
    else:
        seed_reading = _NA if extras.seed_cap_jaccard is None else "shift"

    prune_jaccards = [p.jaccard for p in extras.prune]
    prune_value = _joined(prune_jaccards)
    prune_setting = (
        "/".join(f"$V{{=}}{p.vocab_size}$" for p in extras.prune)
        if extras.prune
        else _NA
    )
    if prune_jaccards and all(j >= 0.90 for j in prune_jaccards):
        prune_reading = "tight"
    elif prune_jaccards:
        prune_reading = "schedule-sensitive"
    else:
        prune_reading = _NA

    merge_value = _count(extras.merge_exhaustion_realised_v)
    merge_reading = (
        r"natural ($<$ cap)"
        if extras.merge_exhaustion_natural
        and extras.merge_exhaustion_realised_v is not None
        and extras.merge_exhaustion_cap is not None
        and extras.merge_exhaustion_realised_v < extras.merge_exhaustion_cap
        else _NA
    )

    body = _redraw_rows(extras.redraws)
    body += [
        rf"Size sweep & PubChem $V{{=}}512$ NMB (5/15/50M) & UL $c_{{100}}$ & "
        rf"{sweep_value} & {sweep_reading} \\",
        rf"Seed cap & PubChem UL $V{{=}}1024$ MB & "
        rf"multi-glyph $J$ ($10^6/8{{\times}}10^6$) & "
        rf"{_f(extras.seed_cap_jaccard)} & {seed_reading} \\",
        rf"Prune schedule & PubChem UL {prune_setting} MB & "
        rf"multi-glyph $J$ (0.75/0.90) & {prune_value} & {prune_reading} \\",
        rf"Merge exhaustion & REAL-Space GPE, cap "
        rf"{_count(extras.merge_exhaustion_cap)} & realized $|\mathcal{{V}}|$ & "
        rf"{merge_value} & {merge_reading} \\",
    ]

    note = (
        r"Off-grid probes: redraws across $3$ subsamples ($5$M each); "
        r"PubChem size sweep "
        r"($V{=}512$ NMB, $5/15/50$M); one-arm seed-cap and prune-schedule "
        r"Jaccards vs.\ "
        r"baseline ($1 =$ identical); REAL-Space \texttt{GpeTrainer} natural "
        r"termination below a $50{,}000$ cap."
    )
    return _table_float(
        caption="Robustness extras: subsample, size sweep, seed-cap, "
        "prune-schedule, merge-exhaustion.",
        label="tab:results-extras",
        colspec="l l l l l",
        header=header,
        body=body,
        note=note,
    )


def _mean_ci(
    mean: float | None,
    ci: tuple[float, float] | None,
    *,
    decimals: int,
    compact: bool = False,
) -> str:
    """Format a mean with its bracketed CI in one cell."""
    if mean is None:
        return _NA
    m = f"{mean:.{decimals}f}"
    if ci is None:
        return m
    sep = "," if compact else ", "
    return f"{m} [{ci[0]:.{decimals}f}{sep}{ci[1]:.{decimals}f}]"


# --------------------------------------------------------------------------- #
# Orchestration + freshness                                                   #
# --------------------------------------------------------------------------- #


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text)
    tmp_path.replace(path)


def is_tables_fresh(*, include_extras: bool = False) -> bool:
    """True iff every ``.tex`` exists and the manifest matches the upstream SHAs."""
    if not RESULTS_MANIFEST.is_file():
        return False
    if not all((RESULTS_TABLES_DIR / name).is_file() for name in TABLE_FILES.values()):
        return False
    try:
        manifest = json.loads(RESULTS_MANIFEST.read_text())
    except json.JSONDecodeError:
        return False
    return (
        manifest.get("include_extras") == include_extras
        and manifest.get("upstream_sha") == extract.upstream_sha_map()
        and manifest.get("audit_sha") == extract.audit_upstream_sha_map()
    )


def write_tables(*, include_extras: bool = False) -> list[Path]:
    """Render and deposit the ``.tex`` tables plus the manifest sidecar.

    The headline tables honour ``include_extras`` (grid-only by default). The
    ``robustness_extras`` table is its own deposit summarising the extras probes,
    so the headline tables stay clean regardless of the flag.
    """
    atomic = _load_atomic_baseline()
    realized_map = _load_realized_dist_map()
    rendered = {
        "seven_measurements": render_seven_measurements(
            extract.measurement_rows(include_extras=include_extras)
        ),
        "three_jaccards": render_three_jaccards(
            extract.jaccard_rows(include_extras=include_extras)
        ),
        "realized_vocab": render_realized_vocab(
            extract.jaccard_rows(include_extras=include_extras)
        ),
        "fertility": render_fertility(
            extract.fertility_rows(include_extras=include_extras), atomic=atomic
        ),
        "nestedness": render_nestedness(
            extract.nestedness_rows(include_extras=include_extras), atomic=atomic
        ),
        "closure": render_closure(extract.closure_rows(include_extras=include_extras)),
        "fg_alignment": render_fg_alignment(
            extract.fg_alignment_rows(include_extras=include_extras)
        ),
        "noncanon": render_noncanon(
            extract.noncanon_rows(include_extras=include_extras), atomic=atomic
        ),
        "distribution": render_distribution(
            extract.distribution_rows(include_extras=include_extras),
            realized_map=realized_map,
        ),
        "absorption": render_absorption(
            extract.absorption_rows(include_extras=include_extras), atomic=atomic
        ),
        "deadzone_nsweep": render_deadzone_nsweep(
            extract.deadzone_nsweep_rows(include_extras=include_extras)
        ),
        "robustness_extras": render_robustness_extras(extract.robustness_extras()),
    }
    written: list[Path] = []
    for key, text in rendered.items():
        path = RESULTS_TABLES_DIR / TABLE_FILES[key]
        _atomic_write_text(path, text)
        written.append(path)

    manifest = {
        "include_extras": include_extras,
        "artifacts": sorted(TABLE_FILES.values()),
        "upstream_sha": extract.upstream_sha_map(),
        "audit_sha": extract.audit_upstream_sha_map(),
    }
    _atomic_write_text(
        RESULTS_MANIFEST, json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return written


__all__ = [
    "RESULTS_MANIFEST",
    "TABLE_FILES",
    "is_tables_fresh",
    "render_absorption",
    "render_arm_exclusive",
    "render_base_glyphs",
    "render_closure",
    "render_composition",
    "render_corpus_contrast",
    "render_deadzone_nsweep",
    "render_distribution",
    "render_fertility",
    "render_fg_alignment",
    "render_multiglyph_split",
    "render_nestedness",
    "render_noncanon",
    "render_realized_vocab",
    "render_robustness_extras",
    "render_seven_measurements",
    "render_shared_core_growth",
    "render_three_jaccards",
    "write_tables",
]
