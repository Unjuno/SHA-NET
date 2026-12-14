# Project SHA-NET

**Mining ASICs for Low-Cost Language Models** · v0.7 · Research prototype · 2026-12-14

## Mission / 研究目的

Reuse retired Bitcoin mining ASICs to reduce the end-to-end cost of training and running language models. Redesign the model and learning algorithm around the actual hardware interface, rather than forcing a conventional LLM onto a fixed-function chip.

廃棄・中古BitcoinマイニングASICを再利用し、LLMの学習・推論を低コスト化する。固定機能ハードウェアから学習方式を設計する。

## Current status

- CPU-only byte-level causal Transformer with sparse expert execution.
- Local SHA-256d nonce-search emulator with synthetic 80-byte headers.
- Matched PRNG routing and an active-compute-matched single-expert dense reference.
- Reproducible training/evaluation and unit tests. See results/REPORT.md.
- No actual ASIC acceleration, low-bit execution, energy measurement or LLM-scale quality claim yet.

In v0.1 each byte has one fixed route through four layers. In v0.2 the previous and current byte determine a context bucket, and the model uses either a fixed path or a learned choice among four paths. Only one FFN expert per layer is evaluated per token. The SHA mode uses a toy 8-zero-bit reporting condition, not a chip-accurate BM1366 model. Routes are prepared on CPU; attention, learning and inference remain on CPU. The experiment is local and does not submit mining jobs to a network.

## Benchmark results

- [v0.1: initial sparse model](results/REPORT.md) · [raw data](results/benchmark.json)
- [v0.2: context-conditioned paths](results/PATH_REPORT.md) · [raw data](results/path_benchmark.json)

v0.2 completed 20 CPU-only training runs (four modes × five seeds). Median held-out byte perplexity: SHA fixed 17.0124, PRNG fixed 16.4176, SHA learned 19.0131, PRNG learned 18.9609. Lower is better. No SHA-specific advantage was demonstrated. The hardware hypothesis remains untested.

- [v0.3: architecture and hardware sensitivity sweep](results/SWEEP_REPORT.md) · [57 CPU runs](results/sweep_runs.csv)

v0.3 screens nine architectures (16 combinations, 48 runs) and confirms selected configurations on three new seeds (9 runs). Median test byte perplexity: 4-layer SHA 21.3348, matched PRNG 20.9385, 8-layer dense 24.1092. These short-budget runs are not directly comparable to v0.2. The analytical hardware grid contains 11,664 scenarios; no device measurements or ASIC-specific acceleration claim.

- [v0.4: online candidate generation and learned decision circuit](results/ONLINE_PATH_REPORT.md) · [25 CPU runs](results/online_paths.csv)

v0.4 uses a new deduplicated technical-docstring corpus and refreshes SHA/PRNG path banks during training. Median test byte perplexity: SHA four-candidate 28.5541, PRNG four-candidate 28.0054, SHA single-path 26.2918, PRNG single-path 26.1140, PRNG single-path with twice the training steps 21.0049. The four-candidate design did not improve quality at fixed steps. Even zero-cost offload of the measured SHA bank work yields only 1.158x median speedup in this toy four-candidate workload. Real hardware, cost and energy remain untested. The project mission is unchanged; results do not establish LLM-scale feasibility or rule out other architectures.

- [v0.5: shared weights and conditional depth](results/DEPTH_REPORT.md) · [30 training runs](results/depth_runs.csv) · [exit evaluations](results/depth_exits.csv)

v0.5 uses a fresh SciPy/pandas docstring corpus. Six architectures/conditions × five seeds. Shared weights reduce trainable parameters from 39,296 to 17,168 (56.3%) versus four independent blocks, but held-out quality is lower. Median test byte perplexity: SHA4 34.7170, PRNG4 34.7215, deterministic Uniform4 33.9160, Uniform8 34.4850, Unshared4 32.2886, Multi16 34.5239. The adaptive exit executes a median 8.1875 of 16 blocks; it is slower and less accurate than the fixed 8-block exit in this experiment. SHA-specific and hardware cost advantages remain unproven. All experiments are CPU-only and use a toy predicate.

- [v0.6: binary residual LM and packed CPU inference](results/BINARY_REPORT.md) · [25 training runs](results/binary_runs.csv) · [packed timing samples](results/packed_timings.json)

v0.6 compares SHA/PRNG/learned/dense binary networks and a floating-point control on a fresh technical-docstring corpus. SHA and PRNG binary median test byte perplexities are 21.5402 and 21.5924; the simpler dense binary baseline is better (20.6987). A width-64 CPU XNOR/popcount implementation matches all logits on 4,096 test contexts of the seed-0 PRNG model and accelerates its cached-FP32 PyTorch reference by 2.69–3.00x. This is CPU software optimization, not mining-ASIC acceleration. Real hardware and energy/cost advantages remain untested.

- [v0.7: nonce-activated sparse associative memory](results/HIT_MEMORY_REPORT.md) · [35 model fits](results/hit_memory_runs.csv) · [feature-generation measurements](results/hit_memory_features.csv) · [environment and data](results/hit_memory_meta.json)

v0.7 uses actual synthetic SHA hits as sparse memory activations, with 3072 slots and six active per three-byte context. Five seeds, 35 model fits (20 neural, 15 count). Median held-out byte PPL: SHA neural 6.9207, PRNG neural 6.8939, compact SHA 7.7556, compact PRNG 7.7940, direct exact CSR n-gram 6.8531. Compact readout reduces trainable parameter payload by 92.14%, but no SHA-specific advantage is established. Cold and warm feature-generation timings are recorded separately. The tiny short-context task does not establish LLM-scale performance; no physical ASIC or energy measurement.

## Reproduce

Python 3.13.5 and PyTorch 2.10.0+cpu were used.

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python -m unittest discover -s tests -v
    python -m experiments.train --steps 120 --seeds 0 1 2 3 4 --output results/local.json
    python -m experiments.path_train --steps 120 --seeds 0 1 2 3 4 --output results/path_reproduction.json

By default the corpus uses installed CPython standard-library docstrings with a file-path-hash split. The raw corpus is not redistributed. Matching corpus hashes require matching installed files. Supply a UTF-8 text file with --corpus for an alternative experiment.

Run the architecture and hardware sensitivity experiments:

    python -m experiments.sweep
    python -m experiments.hardware_scenarios

Run the v0.4 online experiment using the separate corpus:

    pip install numpy==2.3.5 scikit-learn==1.8.0 sympy==1.14.0
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.online_paths --seeds 0 1 2 3 4

Run v0.5 depth-sharing and conditional execution experiments:

    pip install scipy==1.17.0 pandas==2.2.3
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -p test_depth_search.py -v
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.depth_search --steps 100

Run v0.6 binary LM and native CPU inference experiments (little-endian x86-64 with POPCNT and g++ required for native tests):

    pip install matplotlib==3.10.8 networkx==3.6.1 statsmodels==0.14.6
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.binary_lm
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.packed_bench
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -p test_binary_lm.py -v

Run v0.7 sparse memory experiments:

    pip install numpy==2.3.5 scipy==1.17.0 IPython==9.14.0 pydantic==2.13.5 jinja2==3.1.6 requests==2.32.5 httpx==0.28.1 starlette==0.50.0
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -p test_hit_memory.py -v
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.hit_memory

## Evaluation

Compare held-out next-token quality at matched workloads against optimized CPU baselines. Track wall time, preprocessing, energy and total cost including the host, memory and cooling. Do not equate SHA hashes/s with neural operations/s. See docs/hardware_contract.md and docs/roadmap.md.

## References

- NIST FIPS 180-4: https://doi.org/10.6028/NIST.FIPS.180-4
- Bitcoin header layout: https://developer.bitcoin.org/reference/block_chain.html
- ESP-Miner: https://github.com/bitaxeorg/ESP-Miner
- Mujina BM13xx reference (reverse-engineered): https://github.com/256foundation/mujina/blob/main/mujina-miner/src/asic/bm13xx/REFERENCE.md
- CPython licenses: https://docs.python.org/3/license.html

Public research repository; no open-source license has been selected.
