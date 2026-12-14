# v0.6 — Binary residual LM and packed CPU inference

## Scope
The objective remains repurposing discarded mining ASICs for economical language models. This experiment separates binary-network compute from SHA route generation. No physical ASIC, mining service or mining network was used.

## Reproduction
Python 3.13.5, PyTorch 2.10.0+cpu, matplotlib 3.10.8, networkx 3.6.1, statsmodels 0.14.6, NumPy, GCC 14.2.0, AMD EPYC 9V74, one CPU thread; clock and power not measured. Native benchmark requires little-endian x86-64 with POPCNT support; do not load its shared library on other architectures.

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.binary_lm
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.packed_bench
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -p test_binary_lm.py -v

The first command writes the seed-0 PRNG binary checkpoint needed by the second. Actual training was run as seed 0 and seeds 1–4 in two separate processes. Modes were shuffled within seed. Four new tests passed; the full historical suite was not rerun.

## Training design
Byte-level fixed-window next-byte prediction: 12-byte context, width 64, four residual stages, two shared weight banks, one selected expert per stage, AdamW lr .003, 200 steps, batch 64, 12,800 sampled targets per run, five seeds. Binary modes use sign weights and activations with a clipped straight-through estimator; training uses FP32 latent parameters and PyTorch operations, not packed backpropagation. Residual state, embeddings, normalization and output projection remain FP32. Learned routing uses argmax and a local straight-through confidence surrogate, not an exact discrete-selection gradient. Dense binary means one expert per shared bank.

SHA routes use a local synthetic 76-byte prefix plus a 32-bit candidate and an eight-bit toy digest condition. Each hit selects an expert schedule using nonce bit pairs; the 257-bucket table is generated once before training. This is not a real ASIC protocol or a calibrated hardware performance model. There were 332,509 SHA trials and 1,285 accepted toy hits across five SHA runs.

Fresh corpus: installed matplotlib, networkx and statsmodels docstrings, file-hash split, exact duplicate removal. Near-duplicates not checked.
- train 611 files, 4,299,876 bytes, sha256 3dc18d38062031afa103ed3b99d0079cba108600ab207f3c8519cb53cab8d5d7
- val 78 files, 574,899 bytes, sha256 3bdc360cd6e1a7ea57983bffd4036780eb6e863dce15f0ae2d2cd6eeb0d916f5
- test 98 files, 815,185 bytes, sha256 a005feb7567ed0d81e7c4e0452f6dfd2e55c471de7afce56b57de1e54af237b5

## Results
25 training runs. Five-seed medians, test PPL range in brackets. Training times exclude corpus preparation, route preparation and evaluation. Test uses 4,096 deterministic sampled targets.

| Mode | Parameters | Test PPL [min,max] | Median training s | Median route s |
|---|---:|---:|---:|---:|
| SHA binary | 57792 | 21.5402 [20.3962,22.9061] | .757635 | .073136 |
| PRNG binary | 57792 | 21.5924 [20.4429,22.8144] | .753352 | .000282 |
| Learned binary | 61904 | 21.7969 [20.7022,23.1377] | .811204 | .000312 |
| Dense binary | 33216 | 20.6987 [19.9234,21.7605] | .499767 | .000241 |
| PRNG float | 57792 | 20.8548 [19.9223,22.1688] | .548020 | .000339 |

SHA beats PRNG binary in 3/5 paired seeds, dense binary beats SHA in 5/5, and PRNG float beats PRNG binary in 5/5. Learned binary beats PRNG binary in 1/5. No significance or equivalence claim; the simpler baseline is preferable under this budget. Parameter counts differ for dense and learned variants.

## Actual packed CPU inference
C++ implements dot = 64 - 2*popcount(x XOR w) on packed sign bits, followed by exactly scaled FP32 residual accumulation. 32,768 binary weights pack from 131,072 to 4,096 bytes. Other parameters remain FP32; parameter-only theoretical storage is 104,192 versus 231,168 bytes (54.93% reduction). Route tables, metadata, runtime working storage and retained FP32 checkpoint excluded; current benchmark retains the FP32 parameters in memory.

On the seed-0 PRNG binary checkpoint, all logits on 4,096 sampled test contexts matched exactly (observed max absolute error 0). Compared against PyTorch with cached FP32 sign weights, including encoder, router, hidden blocks and output head; seven repeats after one warm-up, interleaved execution order. Compilation, packing, data creation and text generation excluded.

| Batch | Predictions | Median FP32 s | Median packed CPU s | Ratio |
|---|---:|---:|---:|---:|
| 1 | 256 | .0967883 | .0359372 | 2.693x |
| 64 | 4096 | .0464672 | .0155011 | 2.998x |
| 256 | 4096 | .0234246 | .0078721 | 2.976x |

Baseline uses grouped expert dispatch in PyTorch, not an optimized production binary/int8 implementation. Speed includes removal of dispatch overhead; it is not purely an arithmetic speedup, not actual autoregressive generation throughput, and not a mining ASIC result. Neither electricity nor hardware cost measured. This width-64 kernel does not by itself establish scaling to LLMs.

## Decision
- H: mining-ASIC assistance reduces total cost at matched prediction quality.
- T: five modes x five seeds; packed CPU correctness and inference timing.
- D: CPU packed execution passes correctness and improves this reference implementation's speed. ASIC cost/quality hypothesis remains UNCERTAIN. SHA schedules do not establish superiority over conventional routing.
- C: CPU implementation and simple shared binary architecture explain the observed gains.
- U: small corpus/model, short training, five seeds, single checkpoint for timing, virtual CPU, unmeasured power/clock, runtime overhead, precomputed toy SHA routes, no physical ASIC. Combined energy uncertainty unavailable.

Next: retain packed CPU as a strong control. Investigate useful mining-native operations, not another arbitrary routing-table variant; characterize actual chip reporting/transport and compare against CPU alternatives before claiming an ASIC contribution.

Data: binary_runs.csv (rounded per-run measurements), packed_timings.json (timing samples). Reproduction scripts write original-format JSON.
