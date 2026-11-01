# 280 W power cap, side panel open, fan on GPU 1

Variant `pl280-airflow`. The clock holds at the power cap from c=1 to c=4: airflow to the bottom card was the bottleneck.

KV pool: 81,237 tokens (2.48 full 32K sequences)

| shape | conc | done | out tok/s | stream tok/s | decode tok/s | TTFT p50 s | TTFT p95 s | preempt | KV max % | prefix hit % | MTP accept % | usable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| loop | 1 | 2/2 | 35.9 | 46.2 | 46.3 | 9.62 | 11.13 | 0 | 18.6 | 0 | - | yes |
| loop | 2 | 4/4 | 50.8 | 36.5 | 40.9 | 13.52 | 19.22 | 0 | 40.7 | 9.8 | - | yes |
| loop | 4 | 8/8 | 74.7 | 26.1 | 36 | 15.4 | 36.28 | 0 | 70.3 | 14.7 | - | yes |

| level | SM % | mem BW % | power W | power limit W | SM clk MHz | mem clk MHz | GPU temp C | GPU temp max C | fan % | clock limited by | engine busiest thread % | engine total % | API busiest thread % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| loop_c1 | 100 | 96 | 279 | 280 | 1605 | 9501 | 64.5 | 69 | 54 | sw-power-cap 93%, none 6% | 8.9 | 9.9 | 1.5 |
| loop_c2 | 100 | 92 | 279 | 280 | 1605 | 9501 | 71.5 | 73 | 78.5 | sw-power-cap 90%, none 7% | 8.2 | 9.4 | 1.5 |
| loop_c4 | 100 | 88 | 279 | 280 | 1590 | 9501 | 73 | 75 | 80 | sw-power-cap 80%, sw-thermal 14% | 8 | 9.4 | 1.5 |
