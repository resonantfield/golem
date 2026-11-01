# Diagnostic: short context (512 in / 512 out)

Variant `diag-short`, shape `short`. Batching scales at short context (4.2x total at c=8), so the slowdown in run 01 was context-related, or (as later found) appeared only once the card heated up over longer runs.

KV pool: 81,237 tokens (2.48 full 32K sequences)
Usable = all requests completed, 0 preemptions, stream >= 15 tok/s, TTFT p95 <= 45 s.
stream tok/s = 1000/median TPOT (includes stalls during other requests' prefill); decode tok/s = 1000/median ITL (pure decode step).

| shape | conc | done | out tok/s | stream tok/s | decode tok/s | TTFT p50 s | TTFT p95 s | preempt | KV max % | prefix hit % | MTP accept % | usable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| short | 1 | 2/2 | 49 | 50.8 | 50.8 | 0.38 | 0.38 | 0 | 4.2 | 0 | - | yes |
| short | 2 | 4/4 | 87 | 46 | 46.4 | 0.67 | 0.76 | 0 | 8.5 | 0 | - | yes |
| short | 4 | 8/8 | 154.1 | 42.5 | 44 | 1.5 | 1.54 | 0 | 16.9 | 0 | - | yes |
| short | 8 | 16/16 | 208.2 | 30.2 | 29.3 | 3.05 | 3.37 | 0 | 33.9 | 0 | - | yes |
