# smiles-subword-vocabularies

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21228244.svg)](https://doi.org/10.5281/zenodo.21228244)
[![arXiv](https://img.shields.io/badge/arXiv-2607.05691-b31b1b.svg)](https://arxiv.org/abs/2607.05691)
[![ChemRxiv](https://img.shields.io/badge/ChemRxiv-10.26434%2Fchemrxiv.15005925-2a9d8f.svg)](https://doi.org/10.26434/chemrxiv.15005925)
[![Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Demo-Spaces-ffb000.svg)](https://huggingface.co/spaces/hheiden/smiles-subword-vocabularies)

Code and paper for a controlled comparison of how subword tokenizers build their
**vocabularies** over chemistry SMILES. Holding the corpus, the OpenSMILES glyph
base, and the target size fixed, BPE (Smirk-GPE) and Unigram-LM (exact-seeded
C++ SentencePiece `0.2.3`) build vocabularies with **moderate type-level overlap**
($J = 0.204\text{--}0.477$, falling to $0.160$ at $V = 8192$) yet **high
token-weighted overlap** ($J_{\mathrm{w}} = 0.476\text{--}0.835$, rising to
$0.640$ at $V = 8192$): both converge on the high-frequency chemical backbone,
produce strongly nested parses ($\ge 95.4\%$ of molecules at $V \ge 1024$), and
diverge primarily in the vocabulary tail, token uniformity (BPE flatter on all
22 matched conditions), and non-canonical write-stability (Unigram-LM more stable).

In **v2**, Unigram-LM training replaces v1's HuggingFace `tokenizers`
`UnigramTrainer` backend after uncovering an upstream seed-weighting defect in
`make_seed_sentence_pieces`; the paper includes a full v1-to-v2 diagnostic
comparison (`results/data/backend_erratum.json`, `results/tables/backend_erratum.tex`).
The study trains **no language models**. Every result is a property of the
tokenizers and the corpora; the comparison is therefore exactly controlled.

**Interactive demo:** [huggingface.co/spaces/hheiden/smiles-subword-vocabularies](https://huggingface.co/spaces/hheiden/smiles-subword-vocabularies)
— for any molecule, aligns both arms on the shared glyph stream and surfaces the
paper's membership/granularity/compatibility contrasts live (source in `demo/`).

## Layout

```
src/smiles_subword/ # the measurement + pipeline package
  ingest/           # corpus ingest (PubChem, ZINC-22, COCONUT, REAL-Space, tmQM, CycPeptMPDB)
  preprocess/       # canonicalization, dedup, OpenSMILES-conformance filter, dative handling
  tokenize/         # grid training (BPE / Unigram-LM), measurements, audit
scripts/            # CLI drivers, grouped by stage: ingest/ preprocess/ tokenize/ audit/ measure/
results/            # the generation surface (standalone; decoupled from the manuscript)
  data/             # measurement deposits (per-cell JSONs + aggregated tables)
  build/            # table/figure renderers (not part of the package)
  tables/           # rendered LaTeX tables
  figures/          # rendered vector-PDF figures
tests/              # unit + property tests for the above
paper/              # paper.tex, refs.bib (downstream consumer; `make paper` syncs results/ in)
demo/               # interactive Gradio/Pyodide demo (deployed to HF Spaces)
```

## Setup

```bash
make setup   # uv sync --extra figures --extra crosstoolkit --dev — smirk builds from a pinned source fork (needs Rust)
```

## Reproduce

The `Makefile` is the runnable reference for the pipeline; `make help` lists
every target. The reproducible deliverable is the **experiment pipeline** — the
`scripts/` drivers that ingest, preprocess, train the grid, and compute the
measurement deposits — each stage a `make` target run in order:

```
prep  ->  train  ->  audit  ->  measure
```

Re-running it from the raw, SHA-pinned corpora deterministically regenerates the
per-condition measurement data in `results/data/`.

Rendering the manuscript itself (the LaTeX tables, figures, and PDF) is
author-side convenience, not a deliverable; those scripts live under
`results/build/`, outside the package, and read the `results/data/` deposits:

```bash
make reproduce   # re-render the manuscript's tables/figures/PDF from results/data/
```

Corpus prep is per-corpus and config-driven (`configs/preprocess/`); ZINC-22
first assembles its enumerated tranche set (`make tranche-union`). The `Makefile`
header documents the exact per-corpus command sequence; corpus provenance is in
`data/MANIFEST.yaml`.

## Artifacts

Trained tokenizers and full measurement deposits are archived on Zenodo ([10.5281/zenodo.21228244](https://doi.org/10.5281/zenodo.21228244)).
Preprint: [arXiv:2607.05691](https://arxiv.org/abs/2607.05691) · [ChemRxiv:10.26434/chemrxiv.15005925](https://doi.org/10.26434/chemrxiv.15005925).

## Citation

If you use this work, please cite the paper:

```bibtex
@misc{heidenreich2026neardisjoint,
  title        = {{Where to cut, how deep: BPE and Unigram-LM on chemistry SMILES}},
  author       = {Heidenreich, Hunter},
  year         = {2026},
  eprint       = {2607.05691},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL},
  doi          = {10.5281/zenodo.21228244},
  url          = {https://arxiv.org/abs/2607.05691},
  note         = {Also on ChemRxiv: 10.26434/chemrxiv.15005925}
}
```

`CITATION.cff` carries the same metadata for GitHub's "Cite this repository"
button.

## License

Code is released under the [MIT License](LICENSE); the paper text, figures, and
measurement data are CC-BY-4.0. The pinned Smirk fork this depends on remains
Apache-2.0.

## AI Usage Notice

**AI Usage Notice (Non-Binding):** This repository is licensed under the MIT License, and nothing in this notice modifies or restricts those license terms. As a statement of author preference, the author does not consent to Anthropic or Claude models ingesting, training on, or using this repository: open-source work is built for the commons, not for organizations that enclose it, lobby against open research, or ship undisclosed client-side fingerprinting.
