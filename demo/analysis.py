"""Demo presentation layer: load cells, contrast the two arms, render HTML.

Separate from ``segmenter.py`` (the faithful core) so the reproduction logic
stays free of any display concerns. Reads only the shipped ``demo/tokenizers/``
bundle: no smirk, no ``artifacts/``.

The view mirrors the paper's three contrasts (Heidenreich, "Where to cut, how
deep") on one molecule at a time:

* **Membership** - type-level overlap ($J$) is moderate while token-weighted
  overlap is high because both arms share the frequent chemical backbone and
  diverge mainly in the tail.
* **Granularity** - Unigram-LM emits slightly more tokens on average than BPE
  (~2--12% gap across the grid); BPE packs more glyphs per token.
* **Compatibility** - the arms agree on *where* to cut and differ mainly in
  *how deeply*: disagreement is nesting (Unigram cuts where BPE merges), not
  crossing, so BPE's parse is a strict coarsening of Unigram-LM's on the large
  majority of molecules. The nesting diagram draws exactly this.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from segmenter import Piece, Segmenter

TOKENIZERS = Path(__file__).resolve().parent / "tokenizers"

# Paper-wide arm palette (results/build/style.py): BPE blue, Unigram-LM
# vermillion; overlap teal for pieces both arms learned.
C_BPE = "#0072B2"
C_UNI = "#D55E00"
C_SHARED = "#44AA99"

CORPUS_LABELS = {"pubchem": "PubChem", "zinc22": "ZINC-22", "coconut": "COCONUT"}
BOUNDARY_LABELS = {
    "nmb": "NMB - bracket atoms kept opaque",
    "mb": "MB - merges may enter bracket atoms",
}

# Curated examples showcasing all four v2 contrast axes on PubChem/ZINC-22/COCONUT:
# tail divergence (arm-exclusive pieces), crossing conflicts, MB vs NMB boundary
# sensitivity, and canonical vs re-rooted write-stability. Ordered so the default
# molecule displays all legend states on a compact 31-glyph string.
EXAMPLES = {
    "MDI (diisocyanate: both tails + conflict)": "O=C=Nc1ccc(Cc2ccc(N=C=O)cc2)cc1",
    "Cimetidine (Tagamet: UL-only =NC#N + conflict)": "CNC(=NC#N)NCCSCc1nc[nH]c1C",
    "Paper Fig. 3 (cyanoguanidine: tail divergence & conflict)": "CSC(=NC#N)SCCOc1ccccc1Cl",
    "Falcarinol (polyyne: 3 crossing conflicts)": "C=CC#CC#CC(O)CC=CCCCCCCC",
    "Lycopene (carotenoid: +5 PubChem / +14 COCONUT)": "CC(C)=CCCC(C)=CC=CC(C)=CC=CC(C)=CC=CC=C(C)C=CC=C(C)C=CC=C(C)CCC=C(C)C",
    "Piperine (alkaloid: conjugated amide conflict)": "O=C(C=CC=Cc1ccc2c(c1)OCO2)N1CCCCC1",
    "Imatinib (Gleevec: strict coarsening, +5 tokens)": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
    "Arginine zwitterion (toggle MB vs NMB: +6 tokens)": "NC(=[NH2+])NCCC[C@H](N)C(=O)[O-]",
    "Parathion (organophosphate: nitro MB vs NMB)": "CCOP(=S)(OCC)Oc1ccc([N+](=O)[O-])cc1",
    "Aspirin - canonical (Fig. 3: compare with re-rooted)": "CC(=O)Oc1ccccc1C(=O)O",
    "Aspirin - re-rooted SMILES (write-stability: UL steadier)": "O(C(C)=O)c1ccccc1C(=O)O",
    "Serotonin (Fig. 1: backbone convergence)": "NCCc1c[nH]c2ccc(O)cc12",
}

EXAMPLE_NOTES = {
    "MDI (diisocyanate: both tails + conflict)": "PubChem V=1024 MB shows both exclusive tails at once (UL-only O=C=Nc vs BPE-only =Nc, Cc, N=C=O) plus a crossing conflict; switch to ZINC-22 or COCONUT to see it turn strictly nested.",
    "Cimetidine (Tagamet: UL-only =NC#N + conflict)": "UL captures the cyanoguanidine piece =NC#N while BPE splits it after CNC (1 conflict). Toggle MB to NMB to watch the conflict resolve (13 vs 14 tokens).",
    "Paper Fig. 3 (cyanoguanidine: tail divergence & conflict)": "Panel 3 from the paper: UL keeps =NC#N intact while BPE merges CCOc and Cl (1 conflict under MB). Switch to NMB to see strict nesting (9 vs 11).",
    "Falcarinol (polyyne: 3 crossing conflicts)": "Conjugated diyne triggers 3 crossing conflicts across PubChem, ZINC-22, and COCONUT; UL learns C#CC#CC on PubChem and ZINC-22 while BPE learns C=CC, CC#CC, and CC=.",
    "Lycopene (carotenoid: +5 PubChem / +14 COCONUT)": "Long conjugated polyene: on PubChem UL learns =CC=CC=C (34 vs 39, 1 conflict); switch to COCONUT to see a +14 token strict-coarsening gap (33 vs 47).",
    "Piperine (alkaloid: conjugated amide conflict)": "Conjugated diene-amide keeps 1 crossing conflict on PubChem, ZINC-22, and COCONUT (19 vs 21 on PubChem; 19 vs 22 on COCONUT).",
    "Imatinib (Gleevec: strict coarsening, +5 tokens)": "Classic kinase inhibitor with 9 shared learned pieces and zero conflicts on all three corpora (37 vs 42 on PubChem, BPE merges Cc, CN, CC, Nc, nccc).",
    "Arginine zwitterion (toggle MB vs NMB: +6 tokens)": "Toggle MB (15 vs 17) to NMB (21 vs 23) to see the bracket-atom boundary cost +6 tokens for both arms; on COCONUT MB, UL uses 1 fewer token than BPE (18 vs 17).",
    "Parathion (organophosphate: nitro MB vs NMB)": "Switch MB (19 vs 22) to NMB (23 vs 26) to see merging into [N+](=O)[O-] save 4 tokens on both arms while keeping 0 conflicts.",
    "Aspirin - canonical (Fig. 3: compare with re-rooted)": "Canonical RDKit SMILES (13 BPE vs 15 UL, strict coarsening). Compare directly with the re-rooted Aspirin below.",
    "Aspirin - re-rooted SMILES (write-stability: UL steadier)": "Same molecule starting at the ester oxygen: BPE jumps 13 to 17 tokens (bag-instability 0.42) while UL shifts 15 to 17 (bag-instability 0.12).",
    "Serotonin (Fig. 1: backbone convergence)": "Graphical abstract example: both arms share the indole core and differ only on BPE-only NCCc (13 vs 15 tokens, 0 conflicts).",
}


def manifest() -> dict:
    return json.loads((TOKENIZERS / "manifest.json").read_text())


@lru_cache(maxsize=64)
def load(corpus: str, algo: str, vocab_size: int, boundary: str) -> Segmenter:
    name = f"smirk_{algo}_v{vocab_size}_{boundary}"
    return Segmenter.from_dir(TOKENIZERS / corpus / name)


def _glyph_spans(
    glyphs: list[Piece], pieces: list[Piece]
) -> list[tuple[int, int, Piece]]:
    """Map each piece to its [glyph_start, glyph_end) index span."""
    starts = {g.start: i for i, g in enumerate(glyphs)}
    ends = {g.end: i + 1 for i, g in enumerate(glyphs)}
    return [(starts[p.start], ends[p.end], p) for p in pieces]


@dataclass
class Contrast:
    """Both arms' segmentation of one molecule, aligned on the glyph stream."""

    glyphs: list[Piece]
    bpe: list[tuple[int, int, Piece]]  # (glyph_start, glyph_end, piece)
    uni: list[tuple[int, int, Piece]]
    bpe_vocab: set[str]  # multi-glyph pieces the BPE arm learned
    uni_vocab: set[str]  # multi-glyph pieces the Unigram arm learned

    # -- membership --
    @property
    def jaccard(self) -> float:
        union = self.bpe_vocab | self.uni_vocab
        return len(self.bpe_vocab & self.uni_vocab) / len(union) if union else 0.0

    # -- granularity --
    @property
    def n_glyphs(self) -> int:
        return len(self.glyphs)

    def n_tokens(self, arm: str) -> int:
        return len(self.bpe if arm == "bpe" else self.uni)

    def compression(self, arm: str) -> float:
        n = self.n_tokens(arm)
        return self.n_glyphs / n if n else 0.0

    # -- compatibility (nesting) --
    def _cuts(self, arm: str) -> set[int]:
        spans = self.bpe if arm == "bpe" else self.uni
        return {end for _, end, _ in spans[:-1]}

    @property
    def agree(self) -> int:
        return len(self._cuts("bpe") & self._cuts("uni"))

    @property
    def nest(self) -> int:
        return len(self._cuts("uni") - self._cuts("bpe"))

    @property
    def conflict(self) -> int:
        return len(self._cuts("bpe") - self._cuts("uni"))

    @property
    def agree_cuts(self) -> set[int]:
        return self._cuts("bpe") & self._cuts("uni")

    @property
    def conflict_cuts(self) -> set[int]:
        return self._cuts("bpe") - self._cuts("uni")

    @property
    def is_coarsening(self) -> bool:
        """True when every BPE cut is also a Unigram cut (conflict == 0)."""
        return self.conflict == 0

    def _exclusive_used(
        self, spans: list[tuple[int, int, Piece]], other_vocab: set[str]
    ) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for _, _, p in spans:
            if p.is_multiglyph and p.text not in other_vocab and p.text not in seen:
                seen.add(p.text)
                out.append(p.text)
        return out

    @property
    def bpe_only_used(self) -> list[str]:
        return self._exclusive_used(self.bpe, self.uni_vocab)

    @property
    def uni_only_used(self) -> list[str]:
        return self._exclusive_used(self.uni, self.bpe_vocab)


def contrast(corpus: str, vocab_size: int, boundary: str, smiles: str) -> Contrast:
    bpe = load(corpus, "gpe", vocab_size, boundary)
    uni = load(corpus, "unigram", vocab_size, boundary)
    glyphs = bpe.glyphs(smiles)  # glyph base is identical for both arms
    return Contrast(
        glyphs=glyphs,
        bpe=_glyph_spans(glyphs, bpe.segment(smiles)),
        uni=_glyph_spans(glyphs, uni.segment(smiles)),
        bpe_vocab=bpe.multiglyph_pieces,
        uni_vocab=uni.multiglyph_pieces,
    )


# ---- HTML rendering --------------------------------------------------------
def _boxes(
    spans: list[tuple[int, int, Piece]], row: int, arm_color: str, other_vocab: set[str]
) -> str:
    """One arm's token boxes: filled when a learned multi-glyph piece (teal if
    shared with the other arm, else arm hue), hollow outline when a base glyph."""
    out = []
    for gs, ge, p in spans:
        if not p.is_multiglyph:
            style = f"border:1px solid {arm_color};opacity:.45;"
            title = f"{p.text}  (single glyph)"
        else:
            fill = C_SHARED if p.text in other_vocab else arm_color
            shared = "shared by both arms" if p.text in other_vocab else "arm-exclusive"
            style = f"border:1.5px solid {arm_color};background:{fill};opacity:.85;"
            title = f"{p.text}  (learned piece, {shared})"
        out.append(
            f'<div class="nbox" style="grid-column:{gs + 1}/{ge + 1};'
            f'grid-row:{row};{style}" title="{html.escape(title)}"></div>'
        )
    return "".join(out)


def _glyph_cells(c: Contrast) -> str:
    agree_starts = c.agree_cuts
    conflict_starts = c.conflict_cuts
    cells = []
    for i, g in enumerate(c.glyphs):
        if i in conflict_starts:
            cls = "gly conflict"
        elif i in agree_starts:
            cls = "gly cut"
        else:
            cls = "gly"
        cells.append(
            f'<div class="{cls}" style="grid-column:{i + 1};grid-row:2">'
            f"{html.escape(g.text)}</div>"
        )
    return "".join(cells)


def _exclusive_html(c: Contrast) -> str:
    parts = []
    if c.bpe_only_used:
        pills = " ".join(
            f'<code class="excl-pill" style="color:{C_BPE};border-color:{C_BPE}">'
            f"{html.escape(t)}</code>"
            for t in c.bpe_only_used
        )
        parts.append(f"<span><b>BPE-only here:</b> {pills}</span>")
    if c.uni_only_used:
        pills = " ".join(
            f'<code class="excl-pill" style="color:{C_UNI};border-color:{C_UNI}">'
            f"{html.escape(t)}</code>"
            for t in c.uni_only_used
        )
        parts.append(f"<span><b>Unigram-only here:</b> {pills}</span>")
    if not parts:
        return ""
    return f'<div class="excl-pieces">{" &nbsp;|&nbsp; ".join(parts)}</div>'


def _stat(value: str, label: str, color: str = "") -> str:
    col = f"color:{color}" if color else ""
    return f'<div class="stat"><b style="{col}">{value}</b><span>{label}</span></div>'


def render(c: Contrast) -> str:
    n = c.n_glyphs
    uni_boxes = _boxes(c.uni, 1, C_UNI, c.bpe_vocab)
    bpe_boxes = _boxes(c.bpe, 3, C_BPE, c.uni_vocab)
    glyph_cells = _glyph_cells(c)

    coarse = (
        f'<b style="color:{C_BPE}">Yes</b> - BPE only merges further along '
        "Unigram-LM's cuts"
        if c.is_coarsening
        else '<b style="color:#c0392b">No</b> - the arms cross (a rare case)'
    )
    return f"""
<style>
  .nest-wrap {{ overflow-x:auto; padding:4px 0 2px; }}
  .nest {{ display:grid; grid-auto-rows:min-content; gap:0 0;
           grid-template-rows:26px 26px 26px; align-items:center; width:max-content; }}
  .nbox {{ height:22px; border-radius:6px; margin:0 1px; }}
  .gly {{ text-align:center; font-family:ui-monospace,Menlo,monospace; font-size:14px;
          line-height:26px; }}
  .gly.cut {{ box-shadow:inset 1px 0 0 0 #b0b0b0; }}
  .gly.conflict {{ box-shadow:inset 2px 0 0 0 #c0392b; }}
  .rowlab {{ font-size:11px; text-transform:uppercase; letter-spacing:.04em;
             opacity:.7; white-space:nowrap; padding-right:10px; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:16px; font-size:12.5px;
             margin-top:10px; opacity:.85; }}
  .legend span b {{ display:inline-block; width:11px; height:11px; border-radius:3px;
                    margin-right:5px; vertical-align:middle; }}
  .legend span b.conf-bar {{ width:3px; height:12px; border-radius:1px; background:#c0392b; }}
  .excl-pieces {{ display:flex; flex-wrap:wrap; align-items:center; gap:6px 10px;
                  margin-top:10px; font-size:12.5px; }}
  .excl-pill {{ font-family:ui-monospace,Menlo,monospace; font-size:12px;
                padding:1px 5px; border-radius:4px; border:1px solid; background:transparent; }}
  .stats {{ display:flex; flex-wrap:wrap; gap:26px; margin-top:16px;
            padding-top:12px; border-top:1px solid var(--pill-border); }}
  .stat b {{ display:block; font-size:19px; font-weight:600; }}
  .stat span {{ opacity:.7; font-size:12px; }}
  .compat {{ margin-top:14px; font-size:13px; }}
  :root {{ --pill-border:#cfcfcf; }}
  @media (prefers-color-scheme: dark) {{ :root {{ --pill-border:#555; }} }}
</style>
<div style="display:flex;align-items:center">
  <div>
    <div class="rowlab" style="color:{C_UNI}">Unigram-LM &#9650;</div>
    <div class="rowlab" style="height:26px">&nbsp;</div>
    <div class="rowlab" style="color:{C_BPE}">BPE &#9660;</div>
  </div>
  <div class="nest-wrap" style="flex:1">
    <div class="nest" style="grid-template-columns:repeat({n},1.55em)">
      {uni_boxes}{glyph_cells}{bpe_boxes}
    </div>
  </div>
</div>
<div class="legend">
  <span><b style="background:{C_BPE}"></b>BPE-only learned piece</span>
  <span><b style="background:{C_UNI}"></b>Unigram-only learned piece</span>
  <span><b style="background:{C_SHARED}"></b>learned by both</span>
  <span><b style="background:transparent;border:1px solid var(--pill-border)"></b>single glyph (shared base)</span>
  <span><b class="conf-bar"></b>conflicting cut</span>
</div>
{_exclusive_html(c)}
<div class="stats">
  {_stat(str(c.n_tokens("bpe")), f"BPE tokens &middot; {c.compression('bpe'):.2f} glyphs/tok", C_BPE)}
  {_stat(str(c.n_tokens("uni")), f"Unigram tokens &middot; {c.compression('uni'):.2f} glyphs/tok", C_UNI)}
  {_stat(str(c.agree), "shared cuts (agree where)")}
  {_stat(str(c.nest), "nesting cuts (Unigram deeper)")}
  {_stat(str(c.conflict), "conflicting cuts")}
  {_stat(f"{c.jaccard:.1%}", "vocab Jaccard (type overlap)")}
</div>
<div class="compat">Is BPE a strict coarsening of Unigram-LM here? {coarse}.</div>
"""
