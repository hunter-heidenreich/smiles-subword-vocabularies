## Matched pairs (Unigram entropy; BPE zero by construction)

| pair | tier | V | corpus | bnd | H/mol^UL | H/glyph^UL | BPE=0 |
|---|---|--:|---|---|--:|--:|:--:|
| coconut__v1024_mb | headline | 1024 | coconut | mb | 2.0328 | 0.0255 | ✓ |
| coconut__v1024_nmb | headline | 1024 | coconut | nmb | 1.9298 | 0.0242 | ✓ |
| coconut__v256_mb | headline | 256 | coconut | mb | 2.0000 | 0.0251 | ✓ |
| coconut__v256_nmb | headline | 256 | coconut | nmb | 1.8846 | 0.0236 | ✓ |
| coconut__v512_mb | headline | 512 | coconut | mb | 1.9920 | 0.0250 | ✓ |
| coconut__v512_nmb | headline | 512 | coconut | nmb | 1.8939 | 0.0237 | ✓ |
| pubchem__v1024_mb | headline | 1024 | pubchem | mb | 3.7397 | 0.0700 | ✓ |
| pubchem__v1024_mb__size_matched_700k | extras_size_matched | 1024 | pubchem | mb | 3.7286 | 0.0698 | ✓ |
| pubchem__v1024_nmb | headline | 1024 | pubchem | nmb | 3.7619 | 0.0704 | ✓ |
| pubchem__v1024_nmb__size_matched_700k | extras_size_matched | 1024 | pubchem | nmb | 3.7841 | 0.0708 | ✓ |
| pubchem__v2048_mb | sensitivity | 2048 | pubchem | mb | 3.7375 | 0.0699 | ✓ |
| pubchem__v2048_nmb | sensitivity | 2048 | pubchem | nmb | 3.7604 | 0.0704 | ✓ |
| pubchem__v256_mb | headline | 256 | pubchem | mb | 3.7562 | 0.0703 | ✓ |
| pubchem__v256_nmb | headline | 256 | pubchem | nmb | 3.7695 | 0.0705 | ✓ |
| pubchem__v512_mb | headline | 512 | pubchem | mb | 3.7442 | 0.0701 | ✓ |
| pubchem__v512_nmb | headline | 512 | pubchem | nmb | 3.7662 | 0.0705 | ✓ |
| pubchem__v512_nmb__size_15m | extras_size_sweep | 512 | pubchem | nmb | 3.7657 | 0.0705 | ✓ |
| pubchem__v512_nmb__size_5m | extras_size_sweep | 512 | pubchem | nmb | 3.7660 | 0.0705 | ✓ |
| pubchem__v512_nmb__subsample_r1 | extras_subsample_redraw | 512 | pubchem | nmb | 3.7663 | 0.0705 | ✓ |
| pubchem__v512_nmb__subsample_r2 | extras_subsample_redraw | 512 | pubchem | nmb | 3.7873 | 0.0709 | ✓ |
| pubchem__v512_nmb__subsample_r3 | extras_subsample_redraw | 512 | pubchem | nmb | 3.7679 | 0.0705 | ✓ |
| real_space__v1024_mb | anchor | 1024 | real_space | mb | 2.9150 | 0.0612 | ✓ |
| real_space__v1024_nmb | anchor | 1024 | real_space | nmb | 4.9318 | 0.1035 | ✓ |
| zinc22__v1024_mb | headline | 1024 | zinc22 | mb | 3.4091 | 0.0747 | ✓ |
| zinc22__v1024_mb__size_matched_700k | extras_size_matched | 1024 | zinc22 | mb | 3.3390 | 0.0732 | ✓ |
| zinc22__v1024_nmb | headline | 1024 | zinc22 | nmb | 3.4166 | 0.0749 | ✓ |
| zinc22__v1024_nmb__size_matched_700k | extras_size_matched | 1024 | zinc22 | nmb | 3.4163 | 0.0749 | ✓ |
| zinc22__v256_mb | headline | 256 | zinc22 | mb | 2.1363 | 0.0468 | ✓ |
| zinc22__v256_nmb | headline | 256 | zinc22 | nmb | 2.1426 | 0.0470 | ✓ |
| zinc22__v512_mb | headline | 512 | zinc22 | mb | 2.1050 | 0.0461 | ✓ |
| zinc22__v512_nmb | headline | 512 | zinc22 | nmb | 2.0961 | 0.0460 | ✓ |
| zinc22__v512_nmb__subsample_r1 | extras_subsample_redraw | 512 | zinc22 | nmb | 2.0961 | 0.0459 | ✓ |
| zinc22__v512_nmb__subsample_r2 | extras_subsample_redraw | 512 | zinc22 | nmb | 2.0075 | 0.0440 | ✓ |
| zinc22__v512_nmb__subsample_r3 | extras_subsample_redraw | 512 | zinc22 | nmb | 2.0956 | 0.0459 | ✓ |

## Single-arm coordinates

| pair | tier | V | corpus | bnd | arm | H/mol | H/glyph | reason |
|---|---|--:|---|---|---|--:|--:|---|
| pubchem__v1024_mb__seed_uncapped | extras_seed_cap | 1024 | pubchem | mb | unigram | 3.7397 | 0.0700 | extras_single_arm_knob |
| pubchem__v256_mb__prune_shrink_0_9 | extras_prune_schedule | 256 | pubchem | mb | unigram | 3.7559 | 0.0703 | extras_single_arm_knob |
| pubchem__v512_mb__prune_shrink_0_9 | extras_prune_schedule | 512 | pubchem | mb | unigram | 3.7438 | 0.0701 | extras_single_arm_knob |
| real_space__v50000_nmb__merge_exhaustion | extras_merge_exhaustion | 50000 | real_space | nmb | bpe | 0.0000 | 0.0000 | extras_single_arm_knob |
| zinc22__v2048_mb | conditional | 2048 | zinc22 | mb | bpe | 0.0000 | 0.0000 | conditional_negative_branch |
| zinc22__v2048_nmb | conditional | 2048 | zinc22 | nmb | bpe | 0.0000 | 0.0000 | conditional_negative_branch |
