# v0.4 — Online candidate generation and decision circuit (2026-12-14)

## Hypothesis
Can SHA-derived whole-network paths refreshed during training, with CPU loss-based candidate selection and a learned prefix router, improve quality or useful throughput relative to the same PRNG path generator?

## Method
All models: CPU byte LM, 4 layers, width 48, FFN hidden width 64, four experts, one expert per layer per sequence, 156,784 allocated parameters (including a router unused in one-path training). Context 32 bytes, prefix 4 bytes, predict the following 29 targets, batch 8, AdamW lr .003, gradient clipping 1, 5 paired seeds (0–4), randomized mode order within each seed. Cache has 128 buckets, refreshed every 40 training steps. Four-candidate modes evaluate all candidates with the training suffix, choose the lowest-loss path, and train the router on the selected label with weight .25. Evaluation uses only the observed prefix and a new candidate generation. Single-candidate modes also refresh their bank: “fixed” in the code means no candidate selection, not a static bank across steps. The PRNG long control doubles training steps (160 to 320), not an exactly time- or FLOP-matched baseline.

CPU AMD EPYC 9V74, 1 thread, clock unmeasured, Python 3.13.5, PyTorch 2.10.0+cpu; no GPU/ASIC or power measurement. Wall training times include bank generation and lookup, but exclude corpus setup, initialization, evaluation and optimizer construction. No training warm-up. Six local unit tests passed (three original core tests, three new tests).

## Data
New corpus: installed NumPy 2.3.5, scikit-learn 1.8.0, SymPy 1.14.0 docstrings. Files assigned by path hash; exact stripped docstring duplicates removed globally; near-duplicates not checked. No raw corpus redistributed.
- Train: 901 files, 7,945,363 bytes, SHA256 9409ca85ea9be6b3923ea67c3ba22c85bf99d6eb43434512a8cd8b7d002f8ca2
- Validation: 99 files, 989,548 bytes, SHA256 fd2f8f58abf3d6927bdbe5d4d97275289a07f5fed43fcff1cd89b89b3b2e9d3d
- Test: 99 files, 673,907 bytes, SHA256 0d50f65953b9441fa79a6c59a850dfda8134fef06ecc3255ed3708a6d894f866

Evaluation samples 256 deterministic nonoverlapping contexts per split, 7,424 scored target bytes per mode/seed. 37,120 sampled training target bytes per 160-step run; 74,240 per long run. Not comparable to v0.1–v0.3 PPL on the previous corpus. No checkpoints or generation samples saved.

## Results
25 CPU training runs completed. Actual SHA-256d trials: 3,581,694, including 14,055 accepted hits across training and evaluation (synthetic 8-bit condition).
| Mode | Steps | Median test PPL (min–max) | Median accuracy | Median wall train seconds | Median bank seconds |
|---|---:|---:|---:|---:|---:|
| SHA select 4 | 160 | 28.5541 (27.0650–29.2646) | 17.91% | 4.0582 | 0.564717 |
| PRNG select 4 | 160 | 28.0054 (25.7883–30.1542) | 18.51% | 3.3302 | 0.008581 |
| SHA single path | 160 | 26.2918 (24.9858–26.7108) | 18.88% | 2.2346 | 0.147574 |
| PRNG single path | 160 | 26.1140 (25.3902–26.4681) | 18.75% | 2.1841 | 0.007199 |
| PRNG single path long | 320 | 21.0049 (20.0554–21.7467) | 22.02% | 4.1405 | 0.014843 |

Paired PPL wins: SHA vs PRNG 2/5 for both candidate-selection and single-path comparisons. Both four-candidate variants lose to their own single-path comparator in all 5 paired seeds. Median training router agreement with the suffix-informed winner is 30.31% for both modes (nominal uniform four-choice baseline 25%, not an exact chance model in presence of ties or unequal path utility). Long PRNG wins against SHA select on all five seeds, at similar median wall time; it processes twice as many training targets and does not evaluate four paths per target.

## Optimistic offload bound
For each measured run subtract all timed bank work (including cache lookup) from wall training time, assuming identical model and path sequence, zero device/transport/host overhead and no other changes. Median hypothetical time is 3.491711 s for SHA select and 2.083192 s for SHA single; medians of individual speedup ratios are 1.158383x and 1.072495x. This is an upper bound for offloading the measured bank portion of this toy workload, not a real-device prediction and not a general bound for all possible ASIC architectures. No matched-quality benefit established. Four-candidate evaluation (163,840 additional forward byte positions per run) remains on CPU.

## Limitations / decision
The reduced eight-zero-bit CPU predicate is not a chip-accurate 32-bit BM13xx report filter. Actual hit rates, nonce coverage, version rolling, communication, energy and real hardware have not been measured. No candidate distribution improvement is assumed. The context key multiplier 257 is congruent to 1 modulo 128, so the current bucket key is insensitive to prefix-byte permutation; the decision router itself observes ordered prefix bytes. This limits the proposal bank, and is a documented issue to correct in a subsequent separately evaluated experiment. The small models and short runs cannot establish LLM scale performance. Five seeds do not establish equivalence/significance. No energy or cost advantage demonstrated.
- H: reduce useful language-model cost via SHA-derived path search.
- T: 25 matched-seed CPU runs.
- D: this four-path loss-based design fails the screening goal of improving quality at fixed steps against a single path; SHA-specific benefit not demonstrated. Overall real-hardware hypothesis UNCERTAIN.
- C: ordinary CPU PRNG paths and more actual learning explain the observed performance.
- U: timing variance, short runs, router training/inference mismatch, bucket collisions, near-duplicates, toy filter and unmodeled hardware. Combined energy uncertainty is unavailable.

## Reproduction
From repo root:
    pip install -r requirements.txt
    pip install numpy==2.3.5 scikit-learn==1.8.0 sympy==1.14.0
    python -m unittest discover -s tests -v
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.online_paths --seeds 0 1 2 3 4

CSV contains per-run core measured data, not every field of the local full JSON. Raw JSON can be regenerated with the command; wall time varies.

## Next experiment
Prioritize designs with a task-aligned work unit that reduces the host's expensive evaluations or training operations, instead of generating more interchangeable random routes. Investigate direct learned routing, ordered prefix hashing and low-bit shared experts with a fresh validation split, then test actual owned hardware's verified-hit rate. If a proposed ASIC operation can be removed with a faster CPU equivalent at equal quality, retain that control rather than treating it as a successful ASIC model.
