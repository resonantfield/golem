# Diagnostic: prefix caching disabled

Variant `diag-noprefix`, `--extra-args "--no-enable-prefix-caching"`, loop only. Same curve as run 01: prefix caching (and the hybrid model's 'align' mamba cache mode it enables) is not the cause.

KV pool: 86,653 tokens (2.64 full 32K sequences)
Usable = all requests completed, 0 preemptions, stream >= 15 tok/s, TTFT p95 <= 45 s.
stream tok/s = 1000/median TPOT (includes stalls during other requests' prefill); decode tok/s = 1000/median ITL (pure decode step).

| shape | conc | done | out tok/s | stream tok/s | decode tok/s | TTFT p50 s | TTFT p95 s | preempt | KV max % | prefix hit % | MTP accept % | usable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| loop | 1 | 2/2 | 33 | 40.4 | 47.3 | 9.03 | 10.69 | 0 | 19.5 | - | - | yes |
| loop | 2 | 4/4 | 33.4 | 23 | 25.4 | 14.29 | 18.54 | 0 | 36.4 | - | - | yes |
| loop | 4 | 8/8 | 46.1 | 14.1 | 17.7 | 15.65 | 39.86 | 0 | 70.3 | - | - | no |
