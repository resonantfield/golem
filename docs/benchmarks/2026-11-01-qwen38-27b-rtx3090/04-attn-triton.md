# Diagnostic: TRITON_ATTN attention backend

Variant `attn-triton`, `--extra-args "--attention-backend TRITON_ATTN"`, loop only. Same curve as FLASH_ATTN (run 01): not the attention kernel.

KV pool: 81,237 tokens (2.48 full 32K sequences)
Usable = all requests completed, 0 preemptions, stream >= 15 tok/s, TTFT p95 <= 45 s.
stream tok/s = 1000/median TPOT (includes stalls during other requests' prefill); decode tok/s = 1000/median ITL (pure decode step).

| shape | conc | done | out tok/s | stream tok/s | decode tok/s | TTFT p50 s | TTFT p95 s | preempt | KV max % | prefix hit % | MTP accept % | usable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| loop | 1 | 2/2 | 30.4 | 37.3 | 40.6 | 9.92 | 11.87 | 0 | 22 | 0 | - | yes |
| loop | 2 | 4/4 | 32 | 22 | 23.4 | 14.83 | 20.36 | 0 | 40.7 | 9.8 | - | yes |
| loop | 4 | 8/8 | 46.4 | 15 | 18.7 | 17.31 | 40.21 | 0 | 70.3 | 14.7 | - | no |
