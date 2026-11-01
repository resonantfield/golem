# Base: BF16 KV, gpu-memory-utilization 0.92, no power cap, closed case

Variant `base`, `--bench quick`. GPU 1 was thermally throttling (found later, see runs 06-08). Re-summarized after the decode tok/s column was added.

KV pool: 81,237 tokens (2.48 full 32K sequences)
Usable = all requests completed, 0 preemptions, stream >= 15 tok/s, TTFT p95 <= 45 s.
stream tok/s = 1000/median TPOT (includes stalls during other requests' prefill); decode tok/s = 1000/median ITL (pure decode step).

| shape | conc | done | out tok/s | stream tok/s | decode tok/s | TTFT p50 s | TTFT p95 s | preempt | KV max % | prefix hit % | MTP accept % | usable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| writeup | 1 | 2/2 | 21.8 | 23.4 | 23.4 | 18.93 | 20.4 | 0 | 33.9 | 0 | - | yes |
| writeup | 2 | 4/4 | 35.1 | 19.7 | 20.6 | 25.04 | 37.23 | 0 | 65.3 | 5.4 | - | yes |
| writeup | 4 | 8/8 | 42.1 | 16.8 | 19 | 60.19 | 382.11 | 1 | 100 | 4 | - | no |
| loop | 1 | 2/2 | 32.9 | 40.3 | 47.4 | 9.01 | 10.64 | 0 | 22 | 0 | - | yes |
| loop | 2 | 4/4 | 33.7 | 22.9 | 24.5 | 13.54 | 18.61 | 0 | 40.7 | 9.8 | - | yes |
| loop | 4 | 8/8 | 49.2 | 15.6 | 18.1 | 15.95 | 36.35 | 0 | 70.3 | 14.7 | - | yes |
| loop | 6 | 12/12 | 57.3 | 12.4 | 15.7 | 16.4 | 55.59 | 1 | 98.3 | 11.5 | - | no |

Recommended Golem slots: **2** (gating shape: writeup)
