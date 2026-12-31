"""Render the v2 graphical abstract: backbone convergence vs tail divergence.

Two-panel overview pinned to the PubChem ``V=1024`` merge-brackets pair:
- Panel (a): nicotine and serotonin drawn once each, with shared pieces shaded
  in slate (darker = larger), BPE-only merges in blue, and Unigram-LM cuts
  overlaid as vermillion ticks on the exact differing bonds.
- Panel (b): horizontal staircase comparing type overlap ``J``, held-out
  token-weighted overlap ``J_w``, and cut alignment ``J_partial``, paired with
  representative multi-glyph pieces from each set.

Reads the committed tokenizers and the ``jaccard`` / ``nestedness`` deposits.
Skips cleanly when RDKit or the tokenizers are absent.

Usage::

    uv run python results/build/figure_graphical_abstract.py
"""

from __future__ import annotations

import io
import json
import math
import sys
from collections import Counter

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

try:
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D
except ImportError:
    Chem = None
    rdMolDraw2D = None  # noqa: N816

import style
from abstract import assign_atoms_to_pieces

from smiles_subword.config import cell_artifact_name
from smiles_subword.paths import (
    RESULTS_DATA_DIR,
    RESULTS_FIGURES_DIR,
    tokenizer_artifact_dir,
)
from smiles_subword.tokenize.adapters.smirk import SmirkAdapter
from smiles_subword.tokenize.adapters.smirk_unigram import UnigramSmirkAdapter
from smiles_subword.tokenize.measure.jaccard.runner import glyph_tuple_map

CORPUS = "pubchem"
V = 1024
BOUNDARY = "mb"
PAIR_KEY = f"{CORPUS}__v{V}_{BOUNDARY}"

BPE_DIR = tokenizer_artifact_dir(CORPUS, cell_artifact_name("bpe", V, BOUNDARY))
UL_DIR = tokenizer_artifact_dir(CORPUS, cell_artifact_name("unigram", V, BOUNDARY))
JACCARD_JSON = RESULTS_DATA_DIR / "jaccard" / f"{PAIR_KEY}.json"
NESTEDNESS_JSON = RESULTS_DATA_DIR / "nestedness" / f"{PAIR_KEY}.json"
OUT = RESULTS_FIGURES_DIR / "graphical_abstract.pdf"

MOLECULES = (
    ("Nicotine", "CN1CCCC1c1cccnc1", "CN", "C|N"),
    ("Serotonin", "NCCc1c[nH]c2ccc(O)cc12", "NCCc", "NC|C|c"),
)

_SHARED_EXAMPLES = ("=O", "CCCC", "cccnc", "[nH]", "cc", "NC")
_BPE_EXAMPLES = ("CN", "NCCc", "CC", "CO", "C=")
_UL_EXAMPLES = ("O=C=NC", "N#CCNC", "NCCCCn", "OCCCBr")

_NAVY = "#1A4B7C"
_PANEL_W = 1400
_PANEL_H = 680
_SAVE_DPI = 600
_SAVE_METADATA = {"CreationDate": None}

style.apply_base_style()


def _tint(hex_color: str, weight: float = 0.55) -> tuple[float, float, float]:
    r, g, b = to_rgb(hex_color)
    return (1 - weight * (1 - r), 1 - weight * (1 - g), 1 - weight * (1 - b))


def _slate_cmap() -> mpl.colors.LinearSegmentedColormap:
    return mpl.colors.LinearSegmentedColormap.from_list(
        "shared_slate", [_tint(style.REF_GRAY, 0.26), _tint(style.REF_GRAY, 0.62)]
    )


def _canon(smiles: str) -> str:
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))


def _surface(adapter: SmirkAdapter | UnigramSmirkAdapter, smiles: str) -> list[str]:
    return [adapter.id_to_token(i) for i in adapter.encode(smiles)]


def _analyze_molecule(
    smiles: str, bpe: SmirkAdapter, ul: UnigramSmirkAdapter
) -> dict[str, object]:
    bpe_pieces = _surface(bpe, smiles)
    ul_pieces = _surface(ul, smiles)
    bpe_ap = assign_atoms_to_pieces(smiles, bpe_pieces)
    ul_ap = assign_atoms_to_pieces(smiles, ul_pieces)

    bpe_groups: dict[int, set[int]] = {}
    for a, pid in enumerate(bpe_ap):
        bpe_groups.setdefault(pid, set()).add(a)
    ul_groups: dict[int, set[int]] = {}
    for a, pid in enumerate(ul_ap):
        ul_groups.setdefault(pid, set()).add(a)

    shared_atoms = {
        a
        for a in range(len(bpe_ap))
        if bpe_pieces[bpe_ap[a]] == ul_pieces[ul_ap[a]]
        and bpe_groups[bpe_ap[a]] == ul_groups[ul_ap[a]]
    }
    bpe_sizes = Counter(bpe_ap)
    return {
        "smiles": smiles,
        "bpe_pieces": bpe_pieces,
        "ul_pieces": ul_pieces,
        "bpe_ap": bpe_ap,
        "ul_ap": ul_ap,
        "shared_atoms": shared_atoms,
        "bpe_sizes": bpe_sizes,
    }


def _render_mol_panel(
    smiles: str,
    bpe_ap: list[int],
    ul_ap: list[int],
    shared_atoms: set[int],
    bpe_sizes: Counter[int],
    norm: mpl.colors.Normalize,
    slate_cmap: mpl.colors.LinearSegmentedColormap,
) -> tuple[bytes, list[tuple[float, float, float, float]]]:
    mol = Chem.MolFromSmiles(smiles)
    n_atoms = mol.GetNumAtoms()
    if len(bpe_ap) != n_atoms or len(ul_ap) != n_atoms:
        msg = (
            f"atom-mapping mismatch for {smiles!r}: "
            f"({len(bpe_ap)}, {len(ul_ap)}) vs {n_atoms}"
        )
        raise ValueError(msg)

    bpe_diff_color = _tint(style.BPE_COLOR, 0.54)
    atoms = list(range(n_atoms))
    atom_colors = {
        a: (
            slate_cmap(norm(bpe_sizes[bpe_ap[a]]))[:3]
            if a in shared_atoms
            else bpe_diff_color
        )
        for a in atoms
    }
    bonds: list[int] = []
    bond_colors: dict[int, tuple[float, float, float]] = {}
    diff_bonds: list[tuple[int, int]] = []
    for bond in mol.GetBonds():
        a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        same_bpe = bpe_ap[a1] == bpe_ap[a2]
        same_ul = ul_ap[a1] == ul_ap[a2]
        if same_bpe:
            bonds.append(bond.GetIdx())
            if a1 in shared_atoms and a2 in shared_atoms:
                bond_colors[bond.GetIdx()] = slate_cmap(norm(bpe_sizes[bpe_ap[a1]]))[:3]
            else:
                bond_colors[bond.GetIdx()] = bpe_diff_color
            if not same_ul:
                diff_bonds.append((a1, a2))

    drawer = rdMolDraw2D.MolDraw2DCairo(_PANEL_W, _PANEL_H)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.useBWAtomPalette()
    opts.bondLineWidth = 7
    opts.baseFontSize = 1.25
    opts.maxFontSize = 90
    opts.padding = 0.04
    opts.highlightRadius = 0.24
    opts.highlightBondWidthMultiplier = 5
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        highlightAtoms=atoms,
        highlightAtomColors=atom_colors,
        highlightBonds=bonds,
        highlightBondColors=bond_colors,
    )
    drawer.FinishDrawing()

    ticks: list[tuple[float, float, float, float]] = []
    for a1, a2 in diff_bonds:
        p1, p2 = drawer.GetDrawCoords(a1), drawer.GetDrawCoords(a2)
        dx, dy = p2.x - p1.x, p2.y - p1.y
        dist = math.hypot(dx, dy)
        if dist <= 0:
            continue
        mx, my = 0.5 * (p1.x + p2.x), 0.5 * (p1.y + p2.y)
        nx, ny = -dy / dist, dx / dist
        half_len = min(72.0, max(42.0, 0.32 * dist))
        ticks.append(
            (
                mx - nx * half_len,
                my - ny * half_len,
                mx + nx * half_len,
                my + ny * half_len,
            )
        )

    return drawer.GetDrawingText(), ticks


def _load_vocab_sets() -> tuple[set[str], set[str], set[str]]:
    bpe_map = glyph_tuple_map(BPE_DIR, "bpe")
    ul_map = glyph_tuple_map(UL_DIR, "unigram")
    bpe_m = {"".join(t) for t in bpe_map.values() if len(t) >= 2}
    ul_m = {"".join(t) for t in ul_map.values() if len(t) >= 2}
    return bpe_m & ul_m, bpe_m - ul_m, ul_m - bpe_m


def _verify_examples(shared: set[str], bpe_only: set[str], ul_only: set[str]) -> None:
    checks = (
        ("shared", _SHARED_EXAMPLES, shared),
        ("bpe_only", _BPE_EXAMPLES, bpe_only),
        ("ul_only", _UL_EXAMPLES, ul_only),
    )
    for label, examples, bucket in checks:
        missing = [p for p in examples if p not in bucket]
        if missing:
            msg = f"example pieces missing from {label}: {missing}"
            raise ValueError(msg)


def _draw_examples(
    ax: mpl.axes.Axes,
    n_shared: int,
    n_bpe_only: int,
    n_ul_only: int,
) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    total = n_shared + n_bpe_only + n_ul_only
    ax.text(
        0.0,
        0.99,
        f"Representative pieces ({total:,} in union)",
        fontsize=7.3,
        fontweight="bold",
        color=style.MUTED_INK,
        va="top",
        ha="left",
    )

    rows = (
        (0.64, style.REF_GRAY, f"Shared ({n_shared}):", _SHARED_EXAMPLES, ""),
        (
            0.35,
            style.BPE_COLOR,
            f"BPE-only ({n_bpe_only}):",
            _BPE_EXAMPLES,
            "greedy, uncapped",
        ),
        (
            0.06,
            style.UNIGRAM_COLOR,
            f"UL-only ({n_ul_only}):",
            _UL_EXAMPLES,
            r"$\leq$16 glyphs",
        ),
    )
    for y, color, label, pieces, note in rows:
        ax.add_patch(
            Rectangle((0.0, y - 0.04), 0.011, 0.20, facecolor=color, edgecolor="none")
        )
        ax.text(
            0.028,
            y + 0.06,
            label,
            fontsize=6.9,
            fontweight="bold",
            color=color,
            va="center",
            ha="left",
        )
        ax.text(
            0.275,
            y + 0.06,
            "  ".join(pieces),
            fontsize=6.65,
            family="monospace",
            color=style.INK,
            va="center",
            ha="left",
            parse_math=False,
        )
        if note:
            ax.text(
                0.995,
                y + 0.06,
                note,
                fontsize=6.1,
                style="italic",
                color=style.REF_GRAY,
                va="center",
                ha="right",
            )


def main() -> int:
    if Chem is None:
        print("[abstract] skipped: rdkit is not installed (optional for this figure)")
        return 0
    if not (BPE_DIR.exists() and UL_DIR.exists()):
        print(
            f"[abstract] skipped: trained tokenizers not found under "
            f"{BPE_DIR.parent} (deposited to Zenodo, not committed)"
        )
        return 0

    bpe = SmirkAdapter.load(BPE_DIR)
    ul = UnigramSmirkAdapter.load(UL_DIR)

    mol_data: list[tuple[str, str, str, dict[str, object]]] = []
    vmax = 1
    for mol_label, raw_smiles, bpe_diff, ul_diff in MOLECULES:
        info = _analyze_molecule(_canon(raw_smiles), bpe, ul)
        sizes: Counter[int] = info["bpe_sizes"]  # type: ignore[assignment]
        vmax = max(vmax, *sizes.values())
        mol_data.append((mol_label, bpe_diff, ul_diff, info))

    shared, bpe_only, ul_only = _load_vocab_sets()
    _verify_examples(shared, bpe_only, ul_only)
    n_shared, n_bpe_only, n_ul_only = len(shared), len(bpe_only), len(ul_only)
    union = n_shared + n_bpe_only + n_ul_only
    jaccard_type = n_shared / union
    bpe_frac = n_bpe_only / union
    ul_frac = n_ul_only / union

    j_data = json.loads(JACCARD_JSON.read_text())
    n_data = json.loads(NESTEDNESS_JSON.read_text())
    j_w = float(j_data["weighted_jaccard"])
    j_partial = float(n_data["boundary_jaccard"])
    nested_frac = float(n_data["nested_molecule_fraction"])

    slate_cmap = _slate_cmap()
    norm = mpl.colors.Normalize(vmin=1, vmax=vmax)

    fig = plt.figure(figsize=(style.PAGE_WIDTH, 3.22))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[0.46, 0.54], wspace=0.14)
    gs_left = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], hspace=0.38)
    gs_right = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[1], height_ratios=[1.42, 1.0], hspace=0.34
    )

    fig.subplots_adjust(left=0.015, right=0.985, top=0.835, bottom=0.105)

    for r, (mol_label, bpe_diff, ul_diff, info) in enumerate(mol_data):
        bpe_pieces: list[str] = info["bpe_pieces"]  # type: ignore[assignment]
        ul_pieces: list[str] = info["ul_pieces"]  # type: ignore[assignment]
        png, ticks = _render_mol_panel(
            smiles=str(info["smiles"]),
            bpe_ap=info["bpe_ap"],  # type: ignore[arg-type]
            ul_ap=info["ul_ap"],  # type: ignore[arg-type]
            shared_atoms=info["shared_atoms"],  # type: ignore[arg-type]
            bpe_sizes=info["bpe_sizes"],  # type: ignore[arg-type]
            norm=norm,
            slate_cmap=slate_cmap,
        )
        ax = fig.add_subplot(gs_left[r, 0])
        ax.imshow(plt.imread(io.BytesIO(png), format="png"))
        ax.set_axis_off()
        for x1, y1, x2, y2 in ticks:
            ax.plot(
                [x1, x2],
                [y1, y2],
                color="white",
                lw=3.4,
                solid_capstyle="round",
                zorder=4,
            )
            ax.plot(
                [x1, x2],
                [y1, y2],
                color=style.UNIGRAM_COLOR,
                lw=1.9,
                solid_capstyle="round",
                zorder=5,
            )

        delta = len(ul_pieces) - len(bpe_pieces)
        ax.text(
            0.0,
            1.02,
            mol_label,
            transform=ax.transAxes,
            fontsize=7.6,
            fontweight="bold",
            color=style.INK,
            va="bottom",
            ha="left",
        )
        ax.text(
            0.225 if r == 0 else 0.245,
            1.02,
            f"{len(bpe_pieces)} vs. {len(ul_pieces)} ({delta:+d})",
            transform=ax.transAxes,
            fontsize=6.8,
            color=style.MUTED_INK,
            va="bottom",
            ha="left",
        )
        ax.text(
            0.99,
            1.02,
            f"{bpe_diff} vs. {ul_diff}",
            transform=ax.transAxes,
            fontsize=6.35,
            family="monospace",
            color=style.REF_GRAY,
            va="bottom",
            ha="right",
            parse_math=False,
        )

    fig.text(
        0.018,
        0.955,
        "(a) On molecules: backbone converges",
        fontsize=8.6,
        fontweight="bold",
        color=style.INK,
        va="top",
        ha="left",
    )

    legend_handles = [
        Patch(facecolor=_tint(style.REF_GRAY, 0.50), label="Shared piece"),
        Patch(facecolor=_tint(style.BPE_COLOR, 0.54), label="BPE-only merge"),
        Line2D(
            [0],
            [0],
            color=style.UNIGRAM_COLOR,
            lw=2.0,
            solid_capstyle="round",
            label="UL cut",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.24, 0.015),
        ncol=3,
        fontsize=6.8,
        handlelength=1.25,
        handletextpad=0.45,
        columnspacing=1.15,
        frameon=False,
    )

    fig.add_artist(
        Line2D(
            [0.478, 0.478],
            [0.03, 0.95],
            transform=fig.transFigure,
            color=style.GRID_GRAY,
            lw=0.8,
        )
    )

    fig.text(
        0.502,
        0.955,
        "(b) In vocabulary: tail diverges, usage converges",
        fontsize=8.6,
        fontweight="bold",
        color=style.INK,
        va="top",
        ha="left",
    )

    ax_bar = fig.add_subplot(gs_right[0, 0])
    pos = ax_bar.get_position()
    ax_bar.set_position(
        (pos.x0 + 0.095, pos.y0 + 0.01, pos.width - 0.10, pos.height - 0.04)
    )

    bar_h = 0.56
    ys = (2, 1, 0)

    ax_bar.barh(
        ys[0], jaccard_type, height=bar_h, color=style.REF_GRAY, edgecolor="none"
    )
    ax_bar.barh(
        ys[0],
        bpe_frac,
        left=jaccard_type,
        height=bar_h,
        color=_tint(style.BPE_COLOR, 0.28),
        edgecolor="white",
        linewidth=0.6,
    )
    ax_bar.barh(
        ys[0],
        ul_frac,
        left=jaccard_type + bpe_frac,
        height=bar_h,
        color=_tint(style.UNIGRAM_COLOR, 0.28),
        edgecolor="white",
        linewidth=0.6,
    )
    ax_bar.text(
        jaccard_type / 2,
        ys[0],
        f"{jaccard_type:.3f}",
        ha="center",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        color="white",
    )
    ax_bar.text(
        jaccard_type + bpe_frac / 2,
        ys[0],
        f"BPE {bpe_frac * 100:.0f}%",
        ha="center",
        va="center",
        fontsize=6.4,
        fontweight="bold",
        color=style.BPE_COLOR,
    )
    ax_bar.text(
        jaccard_type + bpe_frac + ul_frac / 2,
        ys[0],
        f"UL {ul_frac * 100:.0f}%",
        ha="center",
        va="center",
        fontsize=6.4,
        fontweight="bold",
        color=style.UNIGRAM_COLOR,
    )

    ax_bar.barh(ys[1], j_w, height=bar_h, color=style.OVERLAP_COLOR, edgecolor="none")
    ax_bar.text(
        j_w - 0.025,
        ys[1],
        f"{j_w:.3f}",
        ha="right",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        color="white",
    )
    ax_bar.text(
        j_w + 0.022,
        ys[1],
        f"{j_w / jaccard_type:.1f}\u00d7 type $J$",
        ha="left",
        va="center",
        fontsize=6.4,
        color=style.MUTED_INK,
    )

    ax_bar.barh(ys[2], j_partial, height=bar_h, color=_NAVY, edgecolor="none")
    ax_bar.text(
        j_partial - 0.025,
        ys[2],
        f"{j_partial:.3f}  ({nested_frac * 100:.1f}% nested)",
        ha="right",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color="white",
    )

    ax_bar.set_yticks(ys)
    ax_bar.set_yticklabels(
        [
            "Type overlap\n$J$",
            "Token usage\n$J_{\\mathrm{w}}$",
            "Cut alignment\n$J_{\\partial}$",
        ],
        fontsize=7.0,
        color=style.INK,
    )
    ax_bar.set_xlim(0, 1.02)
    ax_bar.set_ylim(-0.52, 2.52)
    ax_bar.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_bar.set_xticklabels(["0", "0.25", "0.50", "0.75", "1.0"], fontsize=6.8)
    ax_bar.xaxis.grid(visible=True, color=style.GRID_GRAY, linewidth=0.55)
    ax_bar.set_axisbelow(True)
    ax_bar.tick_params(axis="y", length=0, pad=5)
    ax_bar.tick_params(axis="x", length=2.5, width=0.55, pad=2.5)
    style.despine(ax_bar, top=True, right=True, left=False, bottom=False)
    ax_bar.set_title(
        "PubChem $V{=}1024$ (MB)",
        loc="right",
        fontsize=6.7,
        color=style.REF_GRAY,
        pad=5,
    )

    ax_ex = fig.add_subplot(gs_right[1, 0])
    ex_pos = ax_ex.get_position()
    ax_ex.set_position(
        (
            ex_pos.x0 - 0.005,
            ex_pos.y0 - 0.055,
            ex_pos.width + 0.01,
            ex_pos.height + 0.025,
        )
    )
    _draw_examples(ax_ex, n_shared, n_bpe_only, n_ul_only)

    fig.savefig(
        OUT,
        bbox_inches="tight",
        pad_inches=0.04,
        metadata=_SAVE_METADATA,
        dpi=_SAVE_DPI,
    )
    plt.close(fig)
    print(f"[abstract] wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
