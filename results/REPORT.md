# v0.1 benchmark — CPU only

Run configuration: Python 3.13.5, PyTorch 2.10.0+cpu, AMD EPYC 9V74 (virtualized environment, clock not measured), 2 threads, batch 16, context 32 bytes, depth 4, width 48, FFN hidden 64, four experts (one selected per token) or dense one-FFN reference, AdamW lr 0.003, 120 steps, seeds 0–4. Each run sees 61,440 sampled training byte positions; 8,192 held-out target bytes per split. Data: installed CPython docstrings, split by file path (361/47/51 files, 1,192,904/220,997/135,768 bytes). Duplicate docstrings across files are not deduplicated.

| Mode | Parameters | Test PPL median (range) | Top-1 byte accuracy median | Training seconds median (range) | Training bytes/s median (range) | Route generation seconds median |
|---|---:|---:|---:|---:|---:|---:|
| sha | 151,648 | 18.00 (17.40–18.13) | 23.69% | 2.452 (2.341–2.483) | 25,057 (24,744–26,247) | 0.080291 |
| prng | 151,648 | 17.68 (17.60–18.19) | 23.63% | 2.347 (2.207–2.432) | 26,179 (25,268–27,842) | 0.000167 |
| dense | 76,576 | 20.15 (19.37–20.70) | 22.94% | 1.507 (1.415–1.641) | 40,766 (37,442–43,421) | 0.000057 |

Perplexity is exp(mean negative log probability of held-out next bytes); lower is better. Training timing excludes route preparation, validation and test. Timing is preliminary: execution order fixed, no clock/energy measurement or warm-up benchmark.

| Seed | SHA test PPL | PRNG test PPL | Dense test PPL |
|---:|---:|---:|---:|
| 0 | 18.0003 | 17.6008 | 20.4696 |
| 1 | 17.3955 | 17.6846 | 19.3736 |
| 2 | 18.1273 | 17.8446 | 19.9811 |
| 3 | 17.8686 | 17.6744 | 20.1457 |
| 4 | 18.0322 | 18.1920 | 20.6961 |

## Interpretation

- PASS (software correctness only): three unit tests and all 15 runs completed.
- SHA mode is trainable in this tiny causal model. No superiority over the matched PRNG control was demonstrated. Five seeds are preliminary; no equivalence claim or formal significance test.
- Dense has fewer total parameters but the same number of active FFNs per token. It trains faster in this run, with worse PPL at the fixed step budget; not a parameter-matched or equal-quality comparison.
- The SHA backend precomputes routes once, using a toy 8-bit filter and CPU PRNG starting offsets. The actual chip is not used; inference and training run on CPU. This benchmark does not show hardware acceleration.
- No checkpoints or generated text were saved; these are measured held-out prediction results, not a chat-model demo.
- UNCERTAIN (mission): useful throughput at equal quality, wall energy, real hardware interface and total cost remain unmeasured.

Next: context-dependent routing, learned routing, and dynamic valid-hit workloads.
