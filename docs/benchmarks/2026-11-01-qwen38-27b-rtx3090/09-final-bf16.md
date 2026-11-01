# Final: BF16 KV, 0.92, 280 W, airflow

Variant `pl280-bf16`, `--bench quick --bench-observe`, both shapes.

KV pool: 81,237 tokens (2.48 full 32K sequences)
Usable = all requests completed, 0 preemptions, stream >= 15 tok/s, TTFT p95 <= 45 s.
stream tok/s = 1000/median TPOT (includes stalls during other requests' prefill); decode tok/s = 1000/median ITL (pure decode step).

| shape | conc | done | out tok/s | stream tok/s | decode tok/s | TTFT p50 s | TTFT p95 s | preempt | KV max % | prefix hit % | MTP accept % | usable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| writeup | 1 | 2/2 | 37.1 | 42.1 | 41.7 | 19.11 | 20.28 | 0 | 33.9 | 0 | - | yes |
| writeup | 2 | 4/4 | 57.7 | 34.2 | 36.2 | 24.82 | 37.12 | 0 | 65.3 | 5.4 | - | yes |
| writeup | 4 | 8/8 | 67.2 | 26.9 | 32.3 | 60.12 | 238.48 | 1 | 99.2 | 4 | - | no |
| loop | 1 | 2/2 | 36 | 46.3 | 46.4 | 9.6 | 11.08 | 0 | 22.9 | 0 | - | yes |
| loop | 2 | 4/4 | 50.9 | 36.6 | 41 | 13.46 | 19.14 | 0 | 38.1 | 9.8 | - | yes |
| loop | 4 | 8/8 | 74.9 | 26.1 | 36 | 15.41 | 36.28 | 0 | 70.3 | 14.7 | - | yes |
| loop | 6 | 12/12 | 85.9 | 20.6 | 32.2 | 17.86 | 53.79 | 1 | 100 | 11.5 | - | no |

Recommended Golem slots: **2** (gating shape: writeup)

| level | SM % | mem BW % | power W | power limit W | SM clk MHz | mem clk MHz | GPU temp C | GPU temp max C | fan % | clock limited by | engine busiest thread % | engine total % | API busiest thread % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| loop_c1 | 100 | 97 | 279 | 280 | 1620 | 9501 | 60 | 66 | 0 | sw-power-cap 89%, none 10% | 9.4 | 10.4 | 1.9 |
| loop_c2 | 100 | 92 | 279 | 280 | 1620 | 9501 | 70.5 | 73 | 65 | sw-power-cap 92%, none 7% | 8.9 | 9.9 | 1.5 |
| loop_c4 | 100 | 88.5 | 278 | 280 | 1590 | 9501 | 73 | 75 | 80 | sw-power-cap 78%, sw-thermal 15% | 8.9 | 10.4 | 1.5 |
| loop_c6 | 100 | 52 | 278 | 280 | 1560 | 9501 | 74 | 75 | 80 | sw-power-cap 69%, sw-thermal 26% | 14.4 | 15.1 | 1.5 |
| writeup_c1 | 100 | 92 | 246.5 | 280 | 1380 | 9501 | 70 | 72 | 80 | sw-thermal 67%, sw-power-cap 29% | 8 | 8.9 | 1.5 |
| writeup_c2 | 100 | 90 | 255 | 280 | 1455 | 9501 | 71 | 75 | 80 | sw-thermal 61%, sw-power-cap 35% | 7.5 | 8.4 | 1.5 |
| writeup_c4 | 100 | 87 | 263 | 280 | 1545 | 9501 | 73 | 76 | 80 | sw-thermal 54%, sw-power-cap 44% | 7 | 7.9 | 1.5 |
