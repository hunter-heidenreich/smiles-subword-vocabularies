"""Tests for the C++ SentencePiece Unigram-LM backend."""

from __future__ import annotations

import json
import random
from typing import TYPE_CHECKING

import pytest
import sentencepiece as spm
from smirk import SmirkTokenizerFast

from smiles_subword.tokenize.adapters._sp_unigram import (
    _base_alphabet,
    _normalize_smiles,
    _split_chunks,
    _write_exact_seed_file,
    build_pua_chunk_tsv,
    train_sentencepiece_unigram,
)
from smiles_subword.tokenize.adapters.smirk_unigram import UnigramSmirkAdapter

if TYPE_CHECKING:
    from pathlib import Path

_FRAGMENTS = [
    "c1ccccc1",
    "CCO",
    "CC(=O)O",
    "CCN",
    "c1ccncc1",
    "C(=O)N",
    "OCCO",
    "CCCC",
    "c1ccc(Cl)cc1",
    "C#N",
    "c1ccsc1",
    "NS(=O)(=O)",
    "[C@@H]",
    "[O-].[Na+]",
    "C%10CC%10",
]


def _synthetic_corpus(n: int = 800, seed: int = 7) -> list[str]:
    rng = random.Random(seed)
    return [
        "".join(rng.choice(_FRAGMENTS) for _ in range(rng.randint(1, 3)))
        for _ in range(n)
    ]


def test_chunker_matches_smirk_pretokenize_layer_b() -> None:
    atom = SmirkTokenizerFast()
    samples = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "CC(=O)[O-].[Na+]",
        "C%10ccccc%10",
        "C/C=C\\C",
        "  [NH3++]CC[--O]  ",
        "C[13C@H](F)Cl",
        "CCO",
    ]
    for smi in samples:
        fast = _split_chunks(smi, split_structure=True)
        rust = [c for c, _ in atom.pretokenize_layer_b(_normalize_smiles(smi))]
        assert fast == rust


@pytest.mark.parametrize("merge_brackets", [False, True])
def test_viterbi_parity_with_sentencepiece(
    tmp_path: Path, merge_brackets: bool
) -> None:
    mols = _synthetic_corpus(n=600, seed=11)
    smi_path = tmp_path / "train.smi"
    smi_path.write_text("\n".join(mols) + "\n")

    tsv_path = tmp_path / "chunks.tsv"
    gmap_path = tmp_path / "glyph_map.json"
    build_pua_chunk_tsv(
        [smi_path],
        tsv_path,
        gmap_path,
        merge_brackets=merge_brackets,
        split_structure=True,
    )
    c2g: dict[str, str] = json.loads(gmap_path.read_text())
    g2c = {g: c for c, g in c2g.items()}

    # Train SP directly to compare raw piece segmentation against SmirkTokenizerFast.
    sp_prefix = tmp_path / "sp"
    seed_path = tmp_path / "seed.tsv"
    _write_exact_seed_file(
        tsv_path,
        seed_path,
        max_piece_length=16,
        seed_size=1_000_000,
    )
    target_v = 256
    base = _base_alphabet()
    n_multi = target_v - (len(base) + 1)
    spm.SentencePieceTrainer.train(  # type: ignore[attr-defined]
        input=str(tsv_path),
        input_format="tsv",
        model_prefix=str(sp_prefix),
        seed_sentencepieces_file=str(seed_path),
        model_type="unigram",
        vocab_size=n_multi + len(c2g) + 1,
        max_sentence_length=65536,
        max_sentencepiece_length=16,
        seed_sentencepiece_size=1_000_000,
        num_sub_iterations=2,
        shrinking_factor=0.75,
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
    sp = spm.SentencePieceProcessor(model_file=f"{sp_prefix}.model")  # type: ignore[attr-defined]

    tok = train_sentencepiece_unigram(
        [smi_path],
        vocab_size=target_v,
        merge_brackets=merge_brackets,
        split_structure=True,
    )
    assert tok.vocab_size <= target_v
    assert len(tok) == tok.vocab_size + 6

    atom = SmirkTokenizerFast()
    special = set(atom.all_special_tokens)
    eval_mols = _synthetic_corpus(n=200, seed=99)
    for smi in eval_mols:
        smirk_tokens = tok.tokenize(smi, add_special_tokens=False)
        sp_tokens: list[str] = []
        for chunk in _split_chunks(smi, split_structure=True):
            ids = atom(chunk, add_special_tokens=False)["input_ids"]
            gs = [g for g in atom.convert_ids_to_tokens(ids) if g not in special]
            if not gs:
                continue
            # Under NMB, brackets are kept as single glyphs by Smirk's UnigramModel
            # (never merged into multi-glyph pieces).
            if not merge_brackets:
                cur: list[str] = []
                for g in gs:
                    if g in ("[", "]"):
                        if cur:
                            enc_cur = "".join(g2c[x] for x in cur)
                            sp_tokens.extend(
                                "".join(c2g[ch] for ch in p)
                                for p in sp.encode_as_pieces(enc_cur)
                            )
                            cur.clear()
                        sp_tokens.append(g)
                    else:
                        cur.append(g)
                if cur:
                    sp_tokens.extend(
                        "".join(c2g[ch] for ch in p)
                        for p in sp.encode_as_pieces("".join(g2c[x] for x in cur))
                    )
            else:
                sp_tokens.extend(
                    "".join(c2g[ch] for ch in p)
                    for p in sp.encode_as_pieces("".join(g2c[x] for x in gs))
                )
        # Allow rare exact Viterbi ties by comparing length + decoded surface;
        # on this corpus exact sequence matches.
        assert "".join(smirk_tokens) == "".join(sp_tokens)
        assert len(smirk_tokens) == len(sp_tokens), (
            f"token count mismatch on {smi}: {smirk_tokens} vs {sp_tokens}"
        )


def test_determinism_and_base_retention(tmp_path: Path) -> None:
    mols = _synthetic_corpus(n=300, seed=5)
    smi_path = tmp_path / "train.smi"
    smi_path.write_text("\n".join(mols) + "\n")

    a = UnigramSmirkAdapter.train_unigram(
        [smi_path], name="u", vocab_size=256, merge_brackets=False
    )
    b = UnigramSmirkAdapter.train_unigram(
        [smi_path], name="u", vocab_size=256, merge_brackets=False
    )
    dir_a, dir_b = tmp_path / "a", tmp_path / "b"
    a.save(dir_a)
    b.save(dir_b)
    assert (dir_a / "tokenizer.json").read_bytes() == (
        dir_b / "tokenizer.json"
    ).read_bytes()

    tj = json.loads((dir_a / "tokenizer.json").read_text())
    singles = {e["glyphs"][0] for e in tj["model"]["vocab"] if len(e["glyphs"]) == 1}
    assert set(_base_alphabet()).issubset(singles)
    unk = [t for t in tj["added_tokens"] if t["content"] == "[UNK]"]
    assert len(unk) == 1
    assert unk[0]["id"] == len(tj["model"]["vocab"])


def test_hf_fork_backend_still_callable(tmp_path: Path) -> None:
    mols = _synthetic_corpus(n=120, seed=3)
    smi_path = tmp_path / "train.smi"
    smi_path.write_text("\n".join(mols) + "\n")

    ad = UnigramSmirkAdapter.train_unigram(
        [smi_path],
        name="u_hf",
        vocab_size=200,
        merge_brackets=False,
        backend="hf_fork",
    )
    assert ad.vocab_size <= 200
    assert ad.encode("CCO")


def test_exact_seeding_retains_isolated_frequent_bigrams(tmp_path: Path) -> None:
    # Isolated high-frequency bigrams are dropped by SentencePiece 0.2.3 libsais
    # seeding on PUA-encoded chunks; exact seeding preserves them.
    mols = ["C(=O)C"] * 500 + ["CC"] * 200 + ["OC"] * 200 + ["CO"] * 200 + ["CCC"] * 50
    smi_path = tmp_path / "train.smi"
    smi_path.write_text("\n".join(mols) + "\n")

    tok = train_sentencepiece_unigram(
        [smi_path],
        vocab_size=180,
        merge_brackets=False,
        split_structure=True,
        max_piece_length=3,
        seed_size=50,
    )
    tok_dir = tmp_path / "saved"
    tok.save_pretrained(str(tok_dir))
    tj = json.loads((tok_dir / "tokenizer.json").read_text())

    vocab = {tuple(e["glyphs"]): float(e["score"]) for e in tj["model"]["vocab"]}
    assert ("=", "O") in vocab
    assert all(len(g) <= 3 for g in vocab)
    multi = [g for g in vocab if len(g) >= 2]
    assert len(multi) <= 50
    assert vocab[("=", "O")] >= max(vocab[g] for g in multi) - 1e-6
