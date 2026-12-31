# Marginal cross-arm Jaccard per V-step

`fresh_arm = multi(arm, V_upper) \ multi(arm, V_lower)`; marginal J = Jaccard(fresh_bpe, fresh_unigram).

| corpus | bnd | step | fresh BPE | fresh UL | shared | marginal J |
|---|---|---|---|---|---|---|
| coconut | mb | 256->512 | 257 | 256 | 43 | 0.0915 |
| coconut | mb | 512->1024 | 512 | 512 | 21 | 0.0209 |
| coconut | nmb | 256->512 | 257 | 256 | 36 | 0.0755 |
| coconut | nmb | 512->1024 | 512 | 513 | 29 | 0.0291 |
| pubchem | mb | 256->512 | 256 | 256 | 67 | 0.1506 |
| pubchem | mb | 512->1024 | 512 | 512 | 26 | 0.0261 |
| pubchem | mb | 1024->2048 | 1024 | 1024 | 27 | 0.0134 |
| pubchem | nmb | 256->512 | 256 | 256 | 80 | 0.1852 |
| pubchem | nmb | 512->1024 | 512 | 512 | 35 | 0.0354 |
| pubchem | nmb | 1024->2048 | 1025 | 1024 | 22 | 0.0109 |
| zinc22 | mb | 256->512 | 257 | 256 | 76 | 0.1739 |
| zinc22 | mb | 512->1024 | 512 | 512 | 39 | 0.0396 |
| zinc22 | nmb | 256->512 | 257 | 256 | 79 | 0.1820 |
| zinc22 | nmb | 512->1024 | 512 | 512 | 51 | 0.0524 |
