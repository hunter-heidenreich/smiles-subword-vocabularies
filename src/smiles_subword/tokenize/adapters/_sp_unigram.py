"""C++ SentencePiece backend for Smirk-compatible Unigram-LM training.

Reuses Smirk's Layer A/B/C normalization, structural chunking, and glyph
alphabet, trains the Unigram-LM vocabulary with SentencePiece using exact
count-weighted multi-glyph seed frequencies (``seed_sentencepieces_file``),
force-installs the full Smirk base alphabet as length-1 pieces, and serializes
a native Smirk ``Unigram`` ``tokenizer.json`` loaded back through
:class:`smirk.SmirkTokenizerFast`.
"""

from __future__ import annotations

import json
import logging
import re
import tempfile
from collections import Counter
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import sentencepiece as spm
from smirk import SmirkTokenizerFast
from smirk import smirk as rs_smirk  # type: ignore[attr-defined]

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

_PUA_BASE: Final[int] = 0xE000
_PUA_LEN: Final[int] = 0xF8FF - _PUA_BASE + 1
_LAYER_B_REGEX: Final[str] = r"\.|%\d{2}|[\(\)]|[/\\]|\[.*?]|\d"
_LAYER_B_SPLIT_RE: Final[re.Pattern[str]] = re.compile(rf"({_LAYER_B_REGEX})")
_CHUNK_ENCODE_BATCH: Final[int] = 8192


def _normalize_smiles(s: str) -> str:
    return s.strip().replace("++", "+2").replace("--", "-2")


def _split_chunks(s: str, *, split_structure: bool) -> list[str]:
    norm = _normalize_smiles(s)
    if not norm:
        return []
    if not split_structure:
        return [norm]
    return [tok for tok in _LAYER_B_SPLIT_RE.split(norm) if tok]


def _base_alphabet() -> list[str]:
    """Sorted non-special base glyphs from Smirk's bundled ``vocab_smiles.json``."""
    raw: dict[str, int] = json.loads(
        files("smirk").joinpath("vocab_smiles.json").read_text()
    )
    is_special = re.compile(r"\[[A-Z]+?\]")
    return sorted(g for g in raw if not is_special.search(g))


def _stock_tokenize_spec() -> dict[str, str]:
    """Extract Smirk's Layer-A ``outer`` / ``inner`` regex spec."""
    atom = SmirkTokenizerFast()
    with tempfile.TemporaryDirectory() as tmp:
        atom.save_pretrained(tmp)
        tj = json.loads((Path(tmp) / "tokenizer.json").read_text())
    # Stock WordLevel stores the pre_tokenizer regexes on pre_tokenizer.
    pt = tj["pre_tokenizer"]
    return {"outer": pt["outer"], "inner": pt["inner"]}


def build_pua_chunk_tsv(
    corpus_files: Sequence[str | Path],
    tsv_path: Path,
    glyph_map_path: Path,
    *,
    merge_brackets: bool,
    split_structure: bool,
) -> dict[str, int]:
    """Scan ``corpus_files`` into a sorted ``<pua_chunk>\\t<count>`` TSV + glyph map.

    Returns aggregate corpus statistics (``n_rows``, ``total_chunk_tokens``,
    ``unique_raw_chunks``, ``unique_pua_chunks``, ``n_corpus_glyphs``).
    """
    chunk_counts: Counter[str] = Counter()
    n_rows = 0
    total_chunk_tokens = 0
    for fpath in corpus_files:
        with Path(fpath).open() as fh:
            for line in fh:
                chunks = _split_chunks(line, split_structure=split_structure)
                if not chunks:
                    continue
                n_rows += 1
                total_chunk_tokens += len(chunks)
                chunk_counts.update(chunks)

    atom = SmirkTokenizerFast()
    special = set(atom.all_special_tokens)
    g2c: dict[str, str] = {}
    pua_counts: Counter[str] = Counter()
    chunk_list = sorted(chunk_counts)
    for i in range(0, len(chunk_list), _CHUNK_ENCODE_BATCH):
        batch = chunk_list[i : i + _CHUNK_ENCODE_BATCH]
        enc = cast(
            "list[list[int]]",
            atom(batch, add_special_tokens=False)["input_ids"],
        )
        for ch, ids in zip(batch, enc, strict=True):
            glyphs = [
                g
                for g in atom.convert_ids_to_tokens(ids)
                if g not in special and (merge_brackets or g not in ("[", "]"))
            ]
            if not glyphs:
                continue
            chars: list[str] = []
            for g in glyphs:
                cp = g2c.get(g)
                if cp is None:
                    idx = len(g2c)
                    if idx >= _PUA_LEN:
                        raise ValueError(
                            f"glyph count exceeded BMP PUA block ({_PUA_LEN})"
                        )
                    cp = chr(_PUA_BASE + idx)
                    g2c[g] = cp
                chars.append(cp)
            pua_counts["".join(chars)] += chunk_counts[ch]

    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    with tsv_path.open("w") as out:
        for pua_s in sorted(pua_counts):
            out.write(f"{pua_s}\t{pua_counts[pua_s]}\n")

    glyph_map_path.parent.mkdir(parents=True, exist_ok=True)
    glyph_map_path.write_text(json.dumps({c: g for g, c in g2c.items()}))

    return {
        "n_rows": n_rows,
        "total_chunk_tokens": total_chunk_tokens,
        "unique_raw_chunks": len(chunk_counts),
        "unique_pua_chunks": len(pua_counts),
        "n_corpus_glyphs": len(g2c),
    }


def _build_tokenizer_json(
    pieces: list[dict[str, object]],
    *,
    split_structure: bool,
    tokenize_spec: dict[str, str],
) -> dict[str, object]:
    pre_tokenizer: dict[str, object] | None = (
        {
            "type": "Split",
            "pattern": {"Regex": _LAYER_B_REGEX},
            "behavior": "Isolated",
            "invert": False,
        }
        if split_structure
        else None
    )
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": {
            "type": "Sequence",
            "normalizers": [
                {"type": "Replace", "pattern": {"String": "++"}, "content": "+2"},
                {"type": "Replace", "pattern": {"String": "--"}, "content": "-2"},
                {"type": "Strip", "strip_left": True, "strip_right": True},
            ],
        },
        "pre_tokenizer": pre_tokenizer,
        "post_processor": None,
        "decoder": {"type": "Fuse"},
        "model": {
            "type": "Unigram",
            "unk_token": "[UNK]",
            "tokenize": tokenize_spec,
            "vocab": pieces,
        },
    }


def _write_exact_seed_file(
    tsv_path: Path,
    seed_path: Path,
    *,
    max_piece_length: int,
    seed_size: int,
) -> int:
    """Write top count-weighted multi-glyph substrings to a SentencePiece seed TSV."""
    sub_counts: Counter[str] = Counter()
    with tsv_path.open() as fh:
        for line in fh:
            chunk, count_s = line.rstrip("\n").split("\t")
            count = int(count_s)
            n = len(chunk)
            for i in range(n):
                end = min(n, i + max_piece_length)
                for j in range(i + 2, end + 1):
                    sub_counts[chunk[i:j]] += count

    candidates = [(sub, freq) for sub, freq in sub_counts.items() if freq >= 2]
    candidates.sort(key=lambda item: (-item[1] * len(item[0]), item[0]))
    selected = candidates[:seed_size]

    seed_path.parent.mkdir(parents=True, exist_ok=True)
    with seed_path.open("w") as out:
        for sub, freq in selected:
            out.write(f"{sub}\t{freq}\n")
    return len(selected)


def train_sentencepiece_unigram_from_tsv(
    tsv_path: Path,
    glyph_map_path: Path,
    *,
    vocab_size: int = 1024,
    split_structure: bool = True,
    seed_size: int = 1_000_000,
    max_piece_length: int = 16,
    n_sub_iterations: int = 2,
    shrinking_factor: float = 0.75,
) -> SmirkTokenizerFast:
    """Train a Smirk-compatible Unigram-LM tokenizer from a cached PUA TSV."""
    c2g: dict[str, str] = json.loads(glyph_map_path.read_text())
    base = _base_alphabet()
    n_multi_target = max(0, vocab_size - (len(base) + 1))
    sp_vocab_size = max(1, n_multi_target + len(c2g) + 1)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        model_prefix = tmp_dir / "sp"
        seed_path = tmp_dir / "seed.tsv"
        # Bypass SentencePiece 0.2.3 libsais seed extraction (drops valid frequent
        # pieces on 3-byte UTF-8 PUA chunks and truncates counts at 512 MiB chunks).
        _write_exact_seed_file(
            tsv_path,
            seed_path,
            max_piece_length=max_piece_length,
            seed_size=seed_size,
        )
        spm.SentencePieceTrainer.train(  # type: ignore[attr-defined]
            input=str(tsv_path),
            input_format="tsv",
            model_prefix=str(model_prefix),
            seed_sentencepieces_file=str(seed_path),
            model_type="unigram",
            vocab_size=sp_vocab_size,
            max_sentence_length=65536,
            max_sentencepiece_length=max_piece_length,
            seed_sentencepiece_size=seed_size,
            num_sub_iterations=n_sub_iterations,
            shrinking_factor=shrinking_factor,
            character_coverage=1.0,
            split_by_whitespace=False,
            split_by_unicode_script=False,
            split_by_number=False,
            remove_extra_whitespaces=False,
            add_dummy_prefix=False,
            byte_fallback=False,
            normalization_rule_name="identity",
            num_threads=1,
            shuffle_input_sentence=False,
            hard_vocab_limit=False,
            unk_id=0,
            bos_id=-1,
            eos_id=-1,
            pad_id=-1,
        )
        sp = spm.SentencePieceProcessor(model_file=str(model_prefix) + ".model")  # type: ignore[attr-defined]

        single_scores: dict[str, float] = {}
        multi: list[tuple[list[str], float]] = []
        seen_multi: set[tuple[str, ...]] = set()
        for i in range(sp.get_piece_size()):
            piece = sp.id_to_piece(i)
            if piece.startswith("<"):
                continue
            score = float(sp.get_score(i))
            glyphs = [c2g[ch] for ch in piece]
            if len(glyphs) == 1:
                single_scores[glyphs[0]] = score
            else:
                key = tuple(glyphs)
                if key not in seen_multi:
                    seen_multi.add(key)
                    multi.append((glyphs, score))

        if len(single_scores) != len(c2g):
            missing = sorted(set(c2g.values()) - set(single_scores))
            logger.warning(
                "SentencePiece alphabet (%d) smaller than TSV glyph map (%d); "
                "omitted: %s",
                len(single_scores),
                len(c2g),
                missing,
            )

        # Cap multi-glyph count if SentencePiece omitted corpus glyphs, preserving
        # the target n_multi budget matched against BPE.
        if len(multi) > n_multi_target:
            multi.sort(key=lambda item: (-item[1], item[0]))
            multi = multi[:n_multi_target]

        all_scores = list(single_scores.values()) + [sc for _, sc in multi]
        floor = min(all_scores) if all_scores else 0.0
        pieces: list[dict[str, object]] = [
            {"glyphs": [g], "score": single_scores.get(g, floor)} for g in base
        ]
        pieces.extend({"glyphs": g, "score": sc} for g, sc in multi)

        tok_json_path = tmp_dir / "tokenizer.json"
        tok_json = _build_tokenizer_json(
            pieces,
            split_structure=split_structure,
            tokenize_spec=_stock_tokenize_spec(),
        )
        tok_json_path.write_text(json.dumps(tok_json, indent=2))
        rs_tok = rs_smirk.SmirkTokenizer.from_file(str(tok_json_path))
        return SmirkTokenizerFast(tokenizer=rs_tok)


def train_sentencepiece_unigram(
    corpus_files: Sequence[str | Path],
    *,
    vocab_size: int = 1024,
    merge_brackets: bool = False,
    split_structure: bool = True,
    seed_size: int = 1_000_000,
    max_piece_length: int = 16,
    n_sub_iterations: int = 2,
    shrinking_factor: float = 0.75,
) -> SmirkTokenizerFast:
    """Train a Smirk-compatible Unigram-LM tokenizer using C++ SentencePiece."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        tsv_path = tmp_dir / "chunks.tsv"
        glyph_map_path = tmp_dir / "glyph_map.json"
        build_pua_chunk_tsv(
            corpus_files,
            tsv_path,
            glyph_map_path,
            merge_brackets=merge_brackets,
            split_structure=split_structure,
        )
        return train_sentencepiece_unigram_from_tsv(
            tsv_path,
            glyph_map_path,
            vocab_size=vocab_size,
            split_structure=split_structure,
            seed_size=seed_size,
            max_piece_length=max_piece_length,
            n_sub_iterations=n_sub_iterations,
            shrinking_factor=shrinking_factor,
        )


__all__ = [
    "build_pua_chunk_tsv",
    "train_sentencepiece_unigram",
    "train_sentencepiece_unigram_from_tsv",
]
