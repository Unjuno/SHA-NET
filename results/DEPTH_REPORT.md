# v0.5 — Weight sharing and conditional depth (2026-12-14)

## Research question
Can SHA-derived schedules skip actual network computation while preserving quality? Does a shared recurrent-depth block or conditional early exit improve the quality/compute tradeoff?

## Methods
Six modes, paired seeds 0–4, randomized order within seed. A 16-slot depth embedding and one shared causal attention/FFN block are used for five modes. SHA4 and PRNG4 select 4 increasing slots from 1,820 combinations. Both use PRNG-generated 32-bit starting values; SHA4 sweeps local synthetic SHA-256d headers until a toy 8-zero-bit predicate passes. The resulting nonce indexes the combination table modulo 1,820. One schedule is precomputed per ordered prefix bucket (257 buckets); prefix hashing uses multiplier 131 modulo 257, avoiding the previous sum-only key but retaining collisions. Uniform4 and Uniform8 use fixed evenly spaced slots. Unshared4 uses four independent blocks at the same slots as Uniform4. Multi16 executes all 16 sequential stages, trained with equal-weight losses at 4, 8, 16.

Only targets after the observed 4-byte prefix are scored; outputs within the prefix must not be interpreted as causal predictions if the route sees the entire prefix. Adaptive evaluation executes the first 4 stages, measures entropy of the next-byte distribution at the last observed prefix position, and executes stages 5–16 only for selected sequences. Threshold is the validation entropy 2/3 quantile, aiming at average depth 8. Random-matched continuation uses the same number of selected test sequences without labels. This is a retrospective matched-work diagnostic, not a deployed router. Fixed exits and adaptive are evaluated with the same Multi16 weights. Actual batch rows executed are counted, not just masked outputs.

## Environment
AMD EPYC 9V74 virtual CPU, 1 thread, clock not measured; Python 3.13.5, PyTorch 2.10.0+cpu. Float32, width 32, FFN width 48, batch 8, context 32 bytes, 100 AdamW steps at lr .003, gradient clip 1. Per run 23,200 sampled scored training bytes and 5,568 test bytes in 192 windows. Timing excludes preprocessing, route construction (reported separately), optimizer construction, and evaluation. No warm-up or repeat timing within a run. Five new tests passed (ordered keys, route lengths, suffix causality check, actual adaptive block-row count, finite gradient); the entire repository test suite was not rerun.

## New corpus
Installed SciPy 1.17.0 and pandas 2.2.3 docstrings, file-hash split, exact duplicates removed; near-duplicates not checked.
- Train: 540 files, 5,057,836 bytes, SHA256 7e040390c1922a02b68e949ca55d01846b138b54c2b1ddd1498e054a287a28b1
- Validation: 55 files, 955,263 bytes, SHA256 062aa13770cbfe5849961bdf9ee8197bb8ab23a5118625276277254885f11aa0
- Test: 73 files, 788,638 bytes, SHA256 29a3ec965329122e6db771a4d8472b7ec31d6d2f560ff171c4477114b99afff9
New corpus and architecture mean PPL is not directly comparable to prior versions.

## Results (medians over five seeds)
| Mode | Parameters | Test PPL [min–max] | Train seconds | Route seconds | Test batch evaluation seconds |
|---|---:|---:|---:|---:|---:|
| SHA4 | 17168 | 34.7170 [34.3782–36.2952] | .51813 | .067690 | .035666 |
| PRNG4 | 17168 | 34.7215 [34.3808–35.2255] | .52420 | .000177 | .035513 |
| Uniform4 | 17168 | 33.9160 [32.5542–34.5164] | .52375 | .000098 | .035696 |
| Uniform8 | 17168 | 34.4850 [33.1820–34.9522] | .91619 | .000134 | .065263 |
| Unshared4 | 39296 | 32.2886 [29.1193–32.7669] | .60908 | .000097 | .036216 |
| Multi16 | 17168 | 34.5239 [33.6785–35.2767] | 1.85741 | .000211 | .119731 |

30 training runs, 332,509 actual CPU double-SHA attempts, 1,285 accepted toy hits. SHA4 wins 3/5 paired seeds against PRNG4; Uniform4 beats SHA4 5/5. Weight sharing reduces trainable parameters by 56.31% versus Unshared4; quality is worse in median. Storage claim covers parameters only, not activations, optimizer or routing tables. Four selected slots are four actual executions of a single block, not sixteen independent layers.

### Conditional depth on Multi16 (same weights)
| Exit | Median PPL | Median executed blocks per sequence | Median test seconds |
|---|---:|---:|---:|
| Fixed4 | 34.6560 | 4 | .034755 |
| Fixed8 | 34.0726 | 8 | .062136 |
| Fixed16 | 34.5239 | 16 | .116809 |
| Entropy adaptive | 34.7595 | 8.1875 | .087501 |
| Random matched | 34.5922 | 8.1875 | .086557 |

Adaptive removes about 48.8% of block-row evaluations relative to full16 (median depth), but median per-seed wall-time speedup is only 1.331x due to overhead and small-batch execution. It loses to fixed8 on PPL in all five seeds and is slower in all five seeds. Adaptive beats random-matched PPL in 3/5 seeds; no reliable advantage established. Fixed8 PPL is lower than fixed16 in 4/5 seeds at this short budget; deeper computation is not automatically beneficial.

## Decision and limitations
H: at matched quality, replace useful CPU/GPU work with lower-cost ASIC work.
T: 30 matched-seed CPU runs, five new unit tests, fixed and random controls.
D: SHA-selected depth schedules do not pass the current screening goal against deterministic Uniform4. Conditional execution and weight sharing work mechanically, but quality-preserving savings against the best fixed model are not demonstrated. Real ASIC advantage remains UNCERTAIN.
C: fixed schedules or ordinary PRNG are sufficient; entropy at prefix may not predict benefit of deeper computation.
U: five seeds, single short training budget, small byte LM, technical-docstring domain, noisy timings, bucket collisions, prefix-only schedule, toy filter, no actual ASIC, no energy measurements, no low-bit kernels. No claim about production LLMs or noninferiority. Full generation speed is not measured (test time is batched teacher-forced next-byte evaluation). The SHA path table is CPU-generated and static; only the conceptual hardware interface is represented.

## Next design
Stop scaling arbitrary nonce schedules without a task-aligned benefit. Separate shared/low-bit architecture (CPU baseline) from ASIC experiments. A stronger candidate is a verified sparse lookup work unit with demonstrable savings over direct CPU indexing, or a hardware-in-the-loop benchmark measuring returned useful hits and host energy; ordinary Bitcoin mining is not an arbitrary matrix or programmable logic accelerator. First validate real chip I/O and compare with the fastest CPU-only alternative.

## Reproduction
    pip install scipy==1.17.0 pandas==2.2.3
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -p test_depth_search.py -v
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.depth_search --steps 100

Rounded per-run data: depth_runs.csv, depth_exits.csv. The script writes full precision JSON locally; timings will vary.
