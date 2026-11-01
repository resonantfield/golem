# Evidence: Qwen3.8-27B W4A16 on one RTX 3090 (2026-11-01)

Summaries produced by `serving/vllm-worker/bin/bench-worker.sh` (`summary.md`), transcribed per run.
Raw request logs and server logs stay on the host. Runs are in chronological order.

| Run | What changed |
|---|---|
| [01-base-bf16-uncapped](01-base-bf16-uncapped.md) | Base: BF16 KV, gpu-memory-utilization 0.92, no power cap, closed case |
| [02-diag-noprefix](02-diag-noprefix.md) | Diagnostic: prefix caching disabled |
| [03-diag-short](03-diag-short.md) | Diagnostic: short context (512 in / 512 out) |
| [04-attn-triton](04-attn-triton.md) | Diagnostic: TRITON_ATTN attention backend |
| [05-attn-flashinfer](05-attn-flashinfer.md) | Diagnostic: FLASHINFER attention backend |
| [06-diag-obs-uncapped](06-diag-obs-uncapped.md) | Observation: uncapped, closed case |
| [07-pl280-closed-case](07-pl280-closed-case.md) | 280 W power cap, closed case |
| [08-pl280-airflow](08-pl280-airflow.md) | 280 W power cap, side panel open, fan on GPU 1 |
| [09-final-bf16](09-final-bf16.md) | Final: BF16 KV, 0.92, 280 W, airflow |
| [10-final-fp8kv](10-final-fp8kv.md) | Final: fp8 KV, 0.92, 280 W, airflow (chosen configuration) |
