"""Render the v1 vs v2 Unigram-LM backend diagnostic table.

Reads ``results/data/backend_erratum.json`` and emits
``results/tables/backend_erratum.tex`` comparing v1 (HuggingFace ``tokenizers``
``UnigramTrainer`` fork with unweighted suffix-array seed counts) against v2
(exact-seeded C++ ``SentencePiece`` 0.2.3 via ``seed_sentencepieces_file``) on
representative headline conditions plus the PubChem ``V=8192`` scale anchor.

Usage::

    uv run python results/build/table_backend_erratum.py
"""

from __future__ import annotations

import json
import sys
from itertools import groupby

from _corpora import CORPUS_LABEL

from smiles_subword.paths import RESULTS_DATA_DIR, RESULTS_TABLES_DIR

DATA = RESULTS_DATA_DIR / "backend_erratum.json"
OUT = RESULTS_TABLES_DIR / "backend_erratum.tex"

SELECTED_KEYS = (
    "pubchem__v1024_nmb",
    "pubchem__v1024_mb",
    "zinc22__v1024_nmb",
    "coconut__v512_nmb",
    "coconut__v1024_nmb",
    "real_space__v1024_nmb",
)


def _pair_cols(pair_key: str) -> tuple[str, str, str]:
    if pair_key == "pubchem__v8192_nmb__convergence_anchor":
        return "PubChem", "8192", "NMB"
    corpus, rest = pair_key.split("__", 1)
    v_part, bnd = rest.split("_", 1)
    v = int(v_part[1:])
    return CORPUS_LABEL.get(corpus, corpus), str(v), bnd.upper()


def _fmt(val: float | None, decimals: int = 3) -> str:
    return "---" if val is None else f"{val:.{decimals}f}"


def _pct(val: float | None, decimals: int = 1) -> str:
    return "---" if val is None else rf"{val * 100:.{decimals}f}\%"


def _cell(v1: float | None, v2: float | None, decimals: int = 3) -> str:
    if v1 is None and v2 is None:
        return "---"
    return rf"{_fmt(v1, decimals)}$\to${_fmt(v2, decimals)}"


def _cell_pct(v1: float | None, v2: float | None, decimals: int = 1) -> str:
    if v1 is None and v2 is None:
        return "---"
    return rf"{_pct(v1, decimals)}$\to${_pct(v2, decimals)}"


def write_tex_table() -> str:
    payload = json.loads(DATA.read_text())
    by_key = {r["pair_key"]: r for r in payload["grid_v1_vs_v2"]}
    rows = [by_key[k] for k in SELECTED_KEYS if k in by_key]
    anchor = payload.get("scale_anchor_v1_vs_v2")
    if anchor is not None:
        rows.append(anchor)

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \begin{threeparttable}",
        r"  \caption{Backend diagnostic: v1 (HuggingFace \texttt{UnigramTrainer}) "
        r"$\to$ v2 (exact-seeded C++ SentencePiece \texttt{0.2.3}).}",
        r"  \label{tab:backend-erratum}",
        r"  \footnotesize",
        r"  \renewcommand{\arraystretch}{1.10}",
        r"  \setlength{\tabcolsep}{3.5pt}",
        r"  \begin{tabular}{@{}l r l c c c c c c c@{}}",
        r"    \toprule",
        r"    Corpus & $V$ & Bnd & $J$ & $J_{\mathrm{w}}$ & rel$|\Delta f|$ & "
        r"$g/t^{\mathrm{UL}}$ & $\ell_{\mathrm{C{=}O}}^{\mathrm{UL}}$ & "
        r"Nested & $|\Delta D|$ \\",
        r"    \midrule",
    ]
    body_rows = [
        r for r in rows if r["pair_key"] != "pubchem__v8192_nmb__convergence_anchor"
    ]
    anchor_rows = [
        r for r in rows if r["pair_key"] == "pubchem__v8192_nmb__convergence_anchor"
    ]
    for c_corp, c_iter in groupby(
        body_rows, key=lambda r: _pair_cols(r["pair_key"])[0]
    ):
        c_rows = list(c_iter)
        c_cell_first = (
            rf"\multirow{{{len(c_rows)}}}{{*}}{{{c_corp}}}"
            if len(c_rows) > 1
            else c_corp
        )
        emitted_corpus = False
        for v_str, v_iter in groupby(
            c_rows, key=lambda r: _pair_cols(r["pair_key"])[1]
        ):
            v_rows = list(v_iter)
            v_cell_first = (
                rf"\multirow{{{len(v_rows)}}}{{*}}{{{v_str}}}"
                if len(v_rows) > 1
                else v_str
            )
            for v_idx, r in enumerate(v_rows):
                _, _, bnd = _pair_cols(r["pair_key"])
                first_cell = c_cell_first if not emitted_corpus else ""
                v_cell = v_cell_first if v_idx == 0 else ""
                last_cell = _cell(r["v1_abs_dD_nom"], r["v2_abs_dD_nom"], 3)
                lines.append(
                    f"    {first_cell} & {v_cell} & {bnd} & "
                    f"{_cell(r['v1_J_bpe_ul'], r['v2_J_bpe_ul'], 3)} & "
                    f"{_cell(r['v1_Jw_bpe_ul'], r['v2_Jw_bpe_ul'], 3)} & "
                    f"{_cell_pct(r['v1_rel_df'], r['v2_rel_df'], 1)} & "
                    f"{_cell(r['v1_gt_ul'], r['v2_gt_ul'], 2)} & "
                    f"{_cell(r['v1_ell_co_ul'], r['v2_ell_co_ul'], 3)} & "
                    f"{_cell(r['v1_nested_mol'], r['v2_nested_mol'], 3)} & "
                    f"{last_cell} \\\\"
                )
                emitted_corpus = True
    for r in anchor_rows:
        corp, v, bnd = _pair_cols(r["pair_key"])
        lines.append(r"    \midrule")
        first_cell = (
            r"\rowcolor{tbltint}"
            r"\multicolumn{1}{@{}>{\columncolor{tbltint}[0pt][\tabcolsep]}l}"
            rf"{{{corp}}}"
        )
        last_val = _cell(r["v1_abs_dD_nom"], r["v2_abs_dD_nom"], 3)
        last_cell = (
            r"\multicolumn{1}{>{\columncolor{tbltint}[\tabcolsep][0pt]}c@{}}"
            rf"{{{last_val}}}"
        )
        lines.append(
            f"    {first_cell} & {v} & {bnd} & "
            f"{_cell(r['v1_J_bpe_ul'], r['v2_J_bpe_ul'], 3)} & "
            f"{_cell(r['v1_Jw_bpe_ul'], r['v2_Jw_bpe_ul'], 3)} & "
            f"{_cell_pct(r['v1_rel_df'], r['v2_rel_df'], 1)} & "
            f"{_cell(r['v1_gt_ul'], r['v2_gt_ul'], 2)} & "
            f"{_cell(r['v1_ell_co_ul'], r['v2_ell_co_ul'], 3)} & "
            f"{_cell(r['v1_nested_mol'], r['v2_nested_mol'], 3)} & "
            f"{last_cell} \\\\"
        )
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \begin{tablenotes}[flushleft]",
        r"    \scriptsize\color{tblnote}\setlength{\itemsep}{1pt}",
        r"    \item \emph{Notes.} Representative v1 vs.\ v2 cells "
        r"(Nested $=$ zero-conflict fraction; --- $=$ not evaluated). "
        r"Tinted row: $V{=}8192$ anchor; full $22$-cell table in deposit.",
        r"  \end{tablenotes}",
        r"  \end{threeparttable}",
        r"\end{table}",
        "",
    ]
    RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines))
    return str(OUT)


def main() -> int:
    print(f"[erratum-table] wrote {write_tex_table()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
