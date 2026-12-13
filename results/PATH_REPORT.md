# v0.2 — Context-conditioned path selection

## Research question
Can a CPU decision circuit select a whole sparse network path from SHA-256d hit-derived candidates, and improve next-byte prediction versus fixed routes and matched PRNG candidates?

## Method
A causal two-byte key maps into 512 context buckets. Each bucket has one fixed path or four candidate paths; each path specifies one expert in each of four layers. SHA and PRNG modes differ only in path-bank generation. Learned modes sample a path at training time and choose the maximum-probability path at evaluation; the chosen softmax weight scales the expert residual. Gradients through the selected weight are a local surrogate, not an unbiased discrete policy-gradient estimator.

## Measurements
CPU: AMD EPYC 9V74, 2 threads, clock unmeasured; PyTorch 2.10.0+cpu, Python 3.13.5, batch 16, context 32 bytes, 120 steps per run, five seeds. Train/validation/test corpus split by CPython module path; test evaluation uses 8,192 bytes. Results: medians and min–max ranges across five runs.

| Mode | Parameters | Test perplexity median [range] | Test byte accuracy median | Training seconds median | Training bytes/s median | Route preparation seconds median |
|---|---:|---:|---:|---:|---:|---:|
| SHA fixed | 151648 | 17.0124 [16.0118–17.2994] | 27.50% | 2.384 | 25777 | 0.170536 |
| PRNG fixed | 151648 | 16.4176 [16.3508–17.4016] | 28.00% | 2.340 | 26257 | 0.000327 |
| SHA learned | 153696 | 19.0131 [18.6460–19.5813] | 24.96% | 2.480 | 24775 | 0.668750 |
| PRNG learned | 153696 | 18.9609 [18.5071–19.3599] | 25.10% | 2.427 | 25314 | 0.001128 |

All six unit tests passed locally. Full measurements: [path_benchmark.json](path_benchmark.json).

## Interpretation
- The context-conditioned fixed SHA model has lower median test perplexity than v0.1's byte-only SHA model (18.0003), but this is a retrospective comparison, not an independently preregistered result.
- PRNG fixed is the strongest median result. SHA fixed beats PRNG fixed in one of five paired seeds. SHA learned beats PRNG learned in zero of five paired seeds.
- Both learned variants underperform the corresponding fixed variant at every seed under this training budget. This does not rule out learned routing with longer training or a better objective.
- The path bank is precomputed on CPU with an eight-bit synthetic reporting condition, not on mining ASICs. No runtime ASIC acceleration, power measurements, or end-to-end cost advantage have been established. The timing comparison excludes preparation and evaluation; the SHA fixed runs were added in a separate invocation.
- H: SHA-derived paths improve useful language-model work at matched quality. D: no SHA-specific advantage demonstrated in this configuration; overall hardware hypothesis remains untested. C: ordinary pseudorandom paths explain the observed behavior. U: short training, five seeds, CPU timing variability, small corpus, toy threshold, collisions and surrogate routing gradient.

## Reproduce
From repository root:

    python -m unittest discover -s tests -v
    python -m experiments.path_train --steps 120 --seeds 0 1 2 3 4 --output results/path_reproduction.json

The reproduction command shuffles all four modes per seed; the original experiment added SHA fixed in a separate process. Data fingerprints and original timing are retained in the JSON.

## Next experiment
Test context-conditioned banks at longer training budgets and directly compare SHA hits with task-aligned proposal methods. Build a real offline ASIC backend and measure verified hit throughput, energy and communication overhead before claiming acceleration. A runtime workload must demonstrate a reason for performing SHA search rather than precomputing or pseudorandomly sampling equivalent routes.
