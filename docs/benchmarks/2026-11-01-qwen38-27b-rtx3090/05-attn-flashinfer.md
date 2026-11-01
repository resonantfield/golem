# Diagnostic: FLASHINFER attention backend

Variant `attn-flashinfer`, `--extra-args "--attention-backend FLASHINFER"` (confirmed in the log: `'attention_backend': 'FLASHINFER'`), loop only. Same curve again.

KV pool: 79,872 tokens (2.44 full 32K sequences)
Usable = all requests completed, 0 preemptions, stream >= 15 tok/s, TTFT p95 <= 45 s.
stream tok/s = 1000/median TPOT (includes stalls during other requests' prefill); decode tok/s = 1000/median ITL (pure decode step).

| shape | conc | done | out tok/s | stream tok/s | decode tok/s | TTFT p50 s | TTFT p95 s | preempt | KV max % | prefix hit % | MTP accept % | usable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| loop | 1 | 2/2 | 29.7 | 35.6 | 39.5 | 9.13 | 10.8 | 0 | 22.4 | 0 | - | yes |
| loop | 2 | 4/4 | 31.6 | 21.3 | 22.4 | 14.31 | 18.84 | 0 | 38.8 | 9.8 | - | yes |
| loop | 4 | 8/8 | 42.9 | 13.5 | 16.2 | 16.43 | 37.77 | 0 | 71.6 | 14.7 | - | no |
