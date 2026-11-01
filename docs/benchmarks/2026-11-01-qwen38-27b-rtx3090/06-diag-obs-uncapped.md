# Observation: uncapped, closed case

Variant `diag-obs` with `--bench-observe`. The SM clock collapses at c=2 while CPU stays idle: the GPU is throttling. Raw dmon samples (every 5th, 2 s apart) are included below.

KV pool: 81,237 tokens (2.48 full 32K sequences)

| shape | conc | done | out tok/s | stream tok/s | decode tok/s | TTFT p50 s | TTFT p95 s | preempt | KV max % | prefix hit % | MTP accept % | usable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| loop | 1 | 2/2 | 34.5 | 42.6 | 47.4 | 8.88 | 10.41 | 0 | 18.6 | 0 | - | yes |
| loop | 2 | 4/4 | 34 | 23.2 | 24.7 | 13.4 | 18.63 | 0 | 40.7 | 9.8 | - | yes |

| level | SM % | mem BW % | power W | SM clk MHz | mem clk MHz | engine busiest thread % | engine total % | API busiest thread % |
|---|---|---|---|---|---|---|---|---|
| loop_c1 | 100 | 77 | 373.5 | 1800 | 9501 | 8.5 | 9.4 | 1.5 |
| loop_c2 | 100 | 52 | 198 | 690 | 9501 | 5.5 | 6.5 | 1 |

dmon samples, loop_c1 (power W, GPU temp C, SM clock MHz):

```
pwr=415 gtemp=67 pclk=1920
pwr=410 gtemp=69 pclk=1905
pwr=418 gtemp=74 pclk=1905
pwr=416 gtemp=79 pclk=1890
pwr=416 gtemp=82 pclk=1860
pwr=370 gtemp=84 pclk=1800
pwr=359 gtemp=86 pclk=1770
pwr=235 gtemp=82 pclk=885
pwr=226 gtemp=81 pclk=885
pwr=226 gtemp=81 pclk=900
```

dmon samples, loop_c2:

```
pwr=148 gtemp=79 pclk=1800
pwr=376 gtemp=86 pclk=1800
pwr=331 gtemp=87 pclk=1680
pwr=289 gtemp=86 pclk=1485
pwr=199 gtemp=83 pclk=690
pwr=199 gtemp=82 pclk=690
pwr=198 gtemp=82 pclk=690
pwr=198 gtemp=81 pclk=705
pwr=199 gtemp=81 pclk=690
pwr=319 gtemp=88 pclk=1650
pwr=193 gtemp=83 pclk=630
pwr=328 gtemp=87 pclk=1665
pwr=178 gtemp=84 pclk=480
pwr=184 gtemp=83 pclk=555
pwr=192 gtemp=82 pclk=615
pwr=192 gtemp=82 pclk=570
pwr=192 gtemp=82 pclk=570
pwr=192 gtemp=81 pclk=570
pwr=192 gtemp=81 pclk=585
```
