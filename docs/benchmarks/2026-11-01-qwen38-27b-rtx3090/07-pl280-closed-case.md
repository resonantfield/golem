# 280 W power cap, closed case

Variant `pl280` after `nvidia-smi -i 1 -pl 280`, with clock-limit reasons captured. c=1 becomes clean (power-cap limited); c=2 and c=4 still hit sw-thermal.

KV pool: 81,237 tokens (2.48 full 32K sequences)

| shape | conc | done | out tok/s | stream tok/s | decode tok/s | TTFT p50 s | TTFT p95 s | preempt | KV max % | prefix hit % | MTP accept % | usable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| loop | 1 | 2/2 | 35.7 | 46 | 46.1 | 9.72 | 11.27 | 0 | 22 | 0 | - | yes |
| loop | 2 | 4/4 | 40.5 | 28.8 | 32.1 | 13.93 | 19.6 | 0 | 40.7 | 9.8 | - | yes |
| loop | 4 | 8/8 | 51.1 | 16.5 | 20.1 | 16.19 | 37.34 | 0 | 70.3 | 14.7 | - | yes |

| level | SM % | mem BW % | power W | power limit W | SM clk MHz | mem clk MHz | GPU temp C | GPU temp max C | clock limited by | engine busiest thread % | engine total % | API busiest thread % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| loop_c1 | 100 | 96 | 279 | 280 | 1582.5 | 9501 | 71 | 79 | sw-power-cap 91%, none 8% | 9.4 | 10.4 | 1.5 |
| loop_c2 | 100 | 59 | 219 | 280 | 1020 | 9501 | 81 | 85 | sw-thermal 60%, sw-power-cap 32% | 7 | 8 | 1.5 |
| loop_c4 | 100 | 50 | 193.5 | 280 | 645 | 9501 | 83 | 87 | sw-thermal 72%, sw-power-cap 24% | 5 | 6 | 1 |
