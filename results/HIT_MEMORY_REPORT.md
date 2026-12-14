# v0.7 — Nonce-activated sparse associative memory LM (2026-12-14)

## Research question

Can a mining-native hit directly activate learned memory features, rather than merely select an otherwise conventional neural network route? Compare the exact same readouts with a cheap deterministic pseudorandom feature generator and with a direct sparse n-gram baseline. The ultimate mission is unchanged: lower the total cost of running and training language models using retired mining ASICs.

## Model and method

Three observed bytes form suffix keys of lengths 1, 2, 3. For each distinct (order, key), generate a synthetic 76-byte prefix and a deterministic 32-bit starting value. In SHA mode, find the first nonce satisfying a local eight-zero-bit double-SHA predicate; in PRNG mode, use the starting value directly (SplitMix64-style mixing). Each nonce selects one slot in each of two separate 512-slot banks. Six banks total: 3072 slots, exactly six active per context. Cache the returned nonce. No future target enters feature generation. This is a local CPU emulator, not a physical ASIC protocol. Real devices need not return the canonical first nonce or support the synthetic filter, so a stable saved mapping would be required if actual asynchronous hits were used.

Three readouts are compared per feature source:
- Count: six hashed count tables with interpolated backoff, alpha 8.
- Neural: six learned 256-dimensional logit rows summed with a learned bias, no hidden matrix product. 786,688 trainable parameters.
- Compact: six learned 16-dimensional embeddings, width-32 projection, a shared nonlinear residual block executed four times, and an output projection. 61,824 trainable parameters.
- ExactCount control: direct suffix keys with CSR count tables and the same alpha-8 backoff, no SHA or pseudorandom feature map.

All methods use identical training examples for each paired seed. Neural methods train for two epochs with Adagrad (lr .25 for neural and .04 for compact), batch 128. Count models fit once. Feature tables are constructed from train, then validation, then test contexts, without observing targets during the construction; test features are not used in training. The warm timing repeats the already populated test cache. This is not online autoregressive generation, and the cold test cache already contains all observed train and validation contexts. The experiment uses three-byte contexts only, not LLM-length context.

## Environment and dataset

AMD EPYC 9V74 virtual CPU, one thread, frequency and power unmeasured, Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, PyTorch 2.10.0+cpu, FP32 neural parameters. Fresh installed technical docstrings: IPython 9.14.0, pydantic 2.13.5, Jinja2 3.1.6, requests 2.32.5, httpx 0.28.1, starlette 0.50.0. File-hash split, exact stripped docstring deduplication; near-duplicates and docstring-boundary windows not removed. Dataset fingerprints in hit_memory_meta.json. Raw corpus not redistributed.

32,768 sampled training targets per seed, 4,096 validation targets and 4,096 fixed test targets. Seeds 0–4, two sequential invocations (0–1 and 2–4), alternating SHA/PRNG order. Four new unit tests passed; historical suite not rerun. A single-seed exploratory run without the compact/CSR variant was discarded from the final comparison. Hyperparameters are exploratory, not a preregistered optimum. No hardware acceleration, power or training at LLM scale.

## Results (five-seed medians and ranges)

| Mode | Test byte PPL [min–max] | Accuracy | Model payload bytes | Fit s | Readout evaluation s |
|---|---:|---:|---:|---:|---:|
| Exact count CSR | 6.8531 [6.7505–6.9724] | 52.22% | 251584 | .009879 | .014042 |
| PRNG neural | 6.8939 [6.8574–7.0331] | 50.00% | 3146752 | .519115 | .005024 |
| SHA neural | 6.9207 [6.8801–7.0605] | 49.68% | 3146752 | .510464 | .004662 |
| SHA compact | 7.7556 [7.7022–7.8837] | 47.66% | 247296 | .691467 | .010469 |
| PRNG compact | 7.7940 [7.6413–7.8972] | 47.61% | 247296 | .738654 | .011023 |
| PRNG count | 12.9634 [12.8149–13.2898] | 37.50% | 3147776 | .013611 | .020612 |
| SHA count | 12.9642 [12.7691–13.4035] | 37.52% | 3147776 | .013148 | .018380 |

35 final model fits (20 neural and 15 count models), 10,990,732 actual CPU double-SHA attempts and 43,242 accepted toy hits counted once per feature source/seed, across train, validation and test. SHA beats its matched PRNG control in 1/5 count, 1/5 neural, and 2/5 compact paired seeds. Exact CSR count beats both neural hash variants in every paired seed. Compact reduces neural parameter payload by 92.14% but increases SHA-mode median PPL by 12.06%. Different readout learning budgets and storage formats are explicitly distinguished. No equivalence or statistical significance claim.

The median complete nonce cache payload is 69,072 bytes (ideal 32-bit key plus 32-bit nonce per entry, excluding Python dictionary overhead). SHA compact thus requires a median 316,368 bytes including cache payload versus 251,584 for exact CSR. Neither number is process RSS; optimizer state, temporary dense predictions, metadata and allocator overhead are excluded. Direct exact CSR is a stronger storage baseline than a dense exact count table.

## Cost of generating the features

| Mode | Median train feature + fit s | Median cold test feature + readout s | Median warm test feature + readout s |
|---|---:|---:|---:|
| SHA neural | 2.853431 | .093111 | .006110 |
| PRNG neural | .532827 | .006281 | .006245 |
| SHA compact | 3.134425 | .098727 | .012156 |
| PRNG compact | .751078 | .012568 | .012215 |
| Exact count | .009879 | .014042 | .014042 |

These are medians of sums of measured components, not a single end-to-end stopwatch. Fit times exclude corpus setup, model/optimizer initialization, and feature generation; feature timing includes unique-key extraction and lookup, as recorded separately. Readout evaluation includes probability/accuracy calculation; no repeated timing or autoregressive throughput measurement. PRNG control includes the same cache machinery, so this is not a fully optimized CPU generator.

At test time a median of 296 previously unseen suffixes required new hits. Under an illustrative fixed 32-zero-bit report predicate and independent uniform digests, an ideal 0.5 TH/s chip produces about 116.4 hits/s in aggregate, corresponding to about 2.54 s for 296 hits at full utilization. For an illustrative 141 TH/s chip capped at 9090 replies/s, the aggregate-rate time is about 32.6 ms. Both scenarios ignore distinct-job scheduling, nonce/version coverage, transport latency, queueing, timeouts, and host costs; they are not hardware measurements or strict per-batch latency bounds. The 32-bit baseline comes from the BM13xx reverse-engineering reference cited in docs/hardware_contract.md; it has not been confirmed on an owned device. Even the optimistic rate estimates must be compared to direct CPU feature generation (median 1.534 ms for the test batch), not to CPU SHA exploration alone.

## Decision

- H: reduce total cost of language-model computation at matched quality by using ASIC-native hit events as learned activations.
- T: paired five-seed comparison with actual toy SHA hits, same-size PRNG models, a CSR exact-count baseline, and cold/warm cache measurements.
- D: hit-activated models train and compact readout saves parameter payload, but SHA-specific quality/cost advantage not demonstrated. The direct n-gram baseline is stronger in this short-context regime. Real hardware hypothesis UNCERTAIN.
- C: ordinary pseudorandom features and the sparse learned readout explain the observed behavior; direct sparse counts are sufficient here.
- U: short context, small dataset, five seeds, unoptimized CPU baselines, exploratory hyperparameters, cache reuse, toy predicate, no physical ASIC, no energy/clock measurement, no generation benchmark.

## Next step

Do not count another arbitrary random schedule or memory index as productive ASIC offload. Retain the packed CPU and direct memory baselines. The next hardware-facing milestone is an independently verified local job/result interface with persistent mapping, measured valid-hit rate, job-change latency, duplicate/stale rates, and wall power. Separately investigate a task-aligned mining-native predicate whose accepted candidate replaces an expensive useful operation, not merely a cheap random number. A real hit stream must beat direct CPU alternatives at matched prediction quality; otherwise the SHA-derived feature generator should not be treated as an accelerator. No purchase or deployment is implied.

## Reproduce

    pip install numpy==2.3.5 scipy==1.17.0 IPython==9.14.0 pydantic==2.13.5 jinja2==3.1.6 requests==2.32.5 httpx==0.28.1 starlette==0.50.0
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -p test_hit_memory.py -v
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.hit_memory --seeds 0 1 2 3 4

The source and tests match the actual local files by Git blob hash. The three result tables retain full measured numeric precision and metadata, with shared feature timing stored once per source and seed. The script generates the combined JSON locally. Timings vary.
