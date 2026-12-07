# serving/

Host-side tooling that runs the model servers Golem talks to. None of this is part of the Golem
container image (it is excluded via `.dockerignore`); each subdirectory is deployed on its GPU host
and exposes an OpenAI-compatible endpoint that a `golem.yaml` backend points at.

| Directory | Serves | Host | Status |
|---|---|---|---|
| [`vllm-worker/`](vllm-worker/README.md) | Golem research workers and Quick (vLLM, one dedicated GPU) | RTX 3090 workstation | in use |

Benchmarks and the reasoning behind each configuration live in [`docs/benchmarks/`](../docs/benchmarks/).
