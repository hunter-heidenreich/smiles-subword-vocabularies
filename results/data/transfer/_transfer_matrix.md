# Transfer matrix (V=1024, nmb)

Off-diagonal = tokenizer trained on `train`, read on `eval`'s held-out split. Diagonal (native) reused from fertility. Penalty = off-domain fertility / native.


## bpe — fertility (penalty vs native)

train\eval | pubchem | zinc22 | coconut | real_space
---|---|---|---|---
pubchem | 36.12 (1.00x) | 32.31 (1.00x) | 54.93 (1.00x) | 32.75 (1.00x)
zinc22 | 36.18 (1.00x) | 32.16 (1.00x) | 55.21 (1.01x) | 32.72 (1.00x)
coconut | 36.01 (1.00x) | 32.35 (1.01x) | 54.88 (1.00x) | 32.82 (1.00x)
real_space | 36.18 (1.00x) | 32.28 (1.00x) | 55.28 (1.01x) | 32.71 (1.00x)

## unigram — fertility (penalty vs native)

train\eval | pubchem | zinc22 | coconut | real_space
---|---|---|---|---
pubchem | 39.00 (1.00x) | 34.72 (1.05x) | 57.83 (0.96x) | 36.42 (1.08x)
zinc22 | 38.02 (0.97x) | 32.93 (1.00x) | 57.03 (0.94x) | 34.07 (1.01x)
coconut | 40.44 (1.04x) | 35.66 (1.08x) | 60.36 (1.00x) | 37.86 (1.12x)
real_space | 37.82 (0.97x) | 33.15 (1.01x) | 56.61 (0.94x) | 33.87 (1.00x)
