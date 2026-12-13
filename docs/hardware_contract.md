# Hardware boundary (draft)

## Goal

Treat a miner as a restricted candidate-search coprocessor. Do not assume access to SHA round functions, arbitrary digests, arbitrary predicates, or gradients.

## Conceptual interfaces

- Job: unique application ID, fixed header fields, nonce-search configuration, reporting filter supported by the chip, time/budget limit.
- Hit: job ID, nonce, any rolled version, timestamp; validated against the original job by the host.
- Backend: submit a job, collect hits, cancel/expire jobs, report errors and telemetry. Actual hardware implementation is future work; the current CPU module only exposes bounded synchronous search.

## v0.1 emulator

- 80-byte synthetic Bitcoin-layout header; 76-byte prefix and a little-endian nonce.
- Bitcoin-style little-endian integer interpretation of the double SHA digest.
- 8 leading zero bits by default for smoke testing, not a real BM13xx reporting setting.
- A CPU PRNG supplies uniform start offsets. The SHA backend searches sequentially from them; the PRNG control uses those offsets directly.
- Four experts: each pair of nonce bits selects an expert in one layer. The model precomputes one route per byte, not per context or training step.
- Does not model version rolling, actual sweep order, fixed nonce address bits, serial protocol, job latency, cancellation, or energy. None of these are presumed supported merely because the simulator works.

## Real-device test (not performed)

On an owned test board and isolated local test setup, use the board's supported open firmware and validate synthetic local jobs against independently calculated reference hashes. Record firmware commit, ASIC model, board revision, actual clock, voltage, wall power, valid result count, duplicate/stale count, job setup and end-to-end result latency. No mining pool is needed. Do not assume a relaxed simulator filter can be configured on hardware.

## Decision rule

Compare useful task completion, not hashes/s. A CPU-only replacement of the SHA route generator is mandatory. Actual system evaluation must account for training/inference cost, preprocessing amortization, communication, RAM, cooling, host CPU, and failed work. Record quality and throughput/energy uncertainty separately. Use a predefined equivalence/noninferiority margin and matched workloads before claiming improvement.
