# Final: fp8 KV, 0.92, 280 W, airflow (chosen configuration)

Variant `pl280-fp8kv`, `--extra-args "--kv-cache-dtype fp8" --bench quick --bench-observe`, both shapes.

KV pool: 141,994 tokens (4.33 full 32K sequences)
Usable = all requests completed, 0 preemptions, stream >= 15 tok/s, TTFT p95 <= 45 s.
stream tok/s = 1000/median TPOT (includes stalls during other requests' prefill); decode tok/s = 1000/median ITL (pure decode step).

| shape | conc | done | out tok/s | stream tok/s | decode tok/s | TTFT p50 s | TTFT p95 s | preempt | KV max % | prefix hit % | MTP accept % | usable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| writeup | 1 | 2/2 | 39.2 | 44.7 | 44.6 | 19.16 | 20.36 | 0 | 20.7 | 0 | - | yes |
| writeup | 2 | 4/4 | 62.4 | 37.5 | 40.5 | 24.78 | 37.07 | 0 | 38.8 | 3.6 | - | yes |
| writeup | 4 | 8/8 | 97.1 | 29.4 | 35.5 | 25.14 | 73.69 | 0 | 70.7 | 5.3 | - | no |
| writeup | 6 | 12/12 | 89.3 | 20.1 | 32.4 | 50.04 | 108.8 | 8 | 100 | 4.2 | - | no |
| loop | 1 | 2/2 | 36.7 | 47.7 | 47.7 | 9.73 | 11.23 | 0 | 14.7 | 0 | - | yes |
| loop | 2 | 4/4 | 51.3 | 37.5 | 43.1 | 13.48 | 19.16 | 0 | 25.9 | 6.6 | - | yes |
| loop | 4 | 8/8 | 76.9 | 27.6 | 40 | 15.05 | 37.57 | 0 | 46.6 | 9.8 | - | yes |
| loop | 6 | 12/12 | 92.8 | 23.2 | 38.4 | 15.36 | 55.95 | 0 | 62.1 | 11 | - | no |
| loop | 8 | 16/16 | 101.1 | 16.4 | 36 | 16.94 | 73.42 | 0 | 81.9 | 11.2 | - | no |

Recommended Golem slots: **2** (gating shape: writeup; TTFT-gated, see the report for why 4 was chosen)

| level | SM % | mem BW % | power W | power limit W | SM clk MHz | mem clk MHz | GPU temp C | GPU temp max C | fan % | clock limited by | engine busiest thread % | engine total % | API busiest thread % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| loop_c1 | 100 | 97 | 279 | 280 | 1575 | 9501 | 68 | 71 | 59 | sw-power-cap 91%, none 8% | 10.4 | 11.4 | 1.5 |
| loop_c2 | 100 | 91.5 | 279 | 280 | 1605 | 9501 | 72 | 74 | 80 | sw-power-cap 78%, sw-thermal 14% | 9.4 | 10.9 | 1.5 |
| loop_c4 | 100 | 84 | 279 | 280 | 1575 | 9501 | 74 | 76 | 80 | sw-power-cap 80%, sw-thermal 14% | 9.4 | 11.4 | 1.5 |
| loop_c6 | 100 | 39 | 278 | 280 | 1650 | 9501 | 74 | 76 | 80 | sw-power-cap 70%, sw-thermal 24% | 56.7 | 58.1 | 1 |
| loop_c8 | 100 | 39 | 278 | 280 | 1650 | 9501 | 74 | 75 | 80 | sw-power-cap 80%, sw-thermal 15% | 99.2 | 99.2 | 0.5 |
| writeup_c1 | 100 | 93 | 247 | 280 | 1290 | 9501 | 70 | 73 | 80 | sw-thermal 66%, sw-power-cap 31% | 8.9 | 10.4 | 1.5 |
| writeup_c2 | 100 | 90 | 255 | 280 | 1410 | 9501 | 72 | 75 | 80 | sw-thermal 53%, sw-power-cap 43% | 8.4 | 9.9 | 1.5 |
| writeup_c4 | 100 | 90 | 256 | 280 | 1380 | 9501 | 72 | 76 | 80 | sw-thermal 53%, sw-power-cap 44% | 8 | 9.4 | 1.5 |
| writeup_c6 | 100 | 88 | 277 | 280 | 1455 | 9501 | 73 | 76 | 79 | sw-power-cap 53%, sw-thermal 45% | 8.9 | 9.9 | 1.5 |
