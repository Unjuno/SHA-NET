# Research roadmap

- P0 (implemented): reproducible CPU micro-LM, exact SHA-256d digest and toy filter, three routing baselines.
- P1: context-dependent sparse routing and trained routing; evaluate fixed-token routes as a control. Parameter-matched and active-compute-matched dense baselines; increase seeds and train to comparable quality.
- P2: reduce CPU work (packed low-bit kernels and grouped dispatch); measure generation latency and wall-energy on a conventional host.
- P3: characterize actual owned ASIC and model reporting rate, I/O overhead and duplicates; implement a hardware backend only after confirming the interface.
- P4: design and test a workload where ASIC search replaces useful expensive computation. Compare PRNG/CPU optimized alternatives and report negative results.
- P5: scale a validated system, not just hash rate. Track total cost at matched model quality.

Every phase is a hypothesis, not a promise of success. The mission is low-cost LLMs using existing mining ASICs, not merely adding SHA to a network.
