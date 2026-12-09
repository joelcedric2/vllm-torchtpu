# Qwen3.8-2.4T MoE (`qwen3_8`)

TPU model directory for the
[`Qwen/Qwen3.8-2.4T-A95B-FP8`](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B-FP8)
checkpoint. It loads as `Qwen3_5MoeForCausalLM`, the Qwen3.5 MoE architecture.
The Qwen3.8 Flash models (`Qwen4Exp*`) are a different architecture and live in
`models/qwen4_exp/`.

- **Support tier**: `Experimental`
- **Owners**: `@xuefgu`, `@lxhfirenking`, `@Caslyn`
- **Tracking issue**:
  [#4363](https://github.com/vllm-project/vllm-torchtpu/issues/4363)

The model code is Qwen3.5's: vLLM's Qwen3.5 MoE implementation on the shared
TPU layers, plus the Qwen3.5 patches in `models/vllm/`. This directory holds
only Qwen3.8-specific code, and code here must not change the behaviour of
Qwen3.5 or any other model. Qwen3.8 runs Qwen3.5's code, so Qwen3.5 changes
also reach it. Validation runs of the production config, planned in
`validation/`, are meant to catch those regressions.

## Directory Layout

The top-level files are the path that works consistently on the production
config below. Hill-climbing work (new kernels and features still being
measured) goes in `experimental/` and moves to the top level with `git mv` once
its end-to-end results are validated. Each entry is added by the first change
that needs it:

- `kernels/`: Qwen3.8-only kernels and model-owned copies of reference kernels
  (each copy records its source path and commit hash in its header).
- `validation/`: serving configs, golden outputs, and accuracy and performance
  baselines for the production config.
- `experimental/`: hill-climbing kernels and features that are not yet part of
  the production config.

The compile cache key covers the paths in `_RUNTIME_CACHE_KEY_PATHS` plus
every `kernels/`, `ops/` and `adapter/` directory under `vllm_torchtpu/models/`,
so keep custom-op bridges and kernel copies in those directories. Another file
the graphs depend on, or a model setting that changes a graph, enters the key
through `register_compile_cache_key` (`compilation/tpu_compiler.py`), called
from runner-side code that runs before the first compile, such as the runner's
`__init__`, not from `register()`.

## Production Config

| Config | Layout | Current entry |
| --- | --- | --- |
| C1: aggregated | Qwen3.8-2.4T-A95B-FP8, TPU8i 16 chips (32 devices), TP32 / DCP8 / DP1 + EP32, HND KV cache layout, routing MoE with MoE sequence parallelism and remote scatter | None yet |

## Coordination

Check and claim work items on
[#4363](https://github.com/vllm-project/vllm-torchtpu/issues/4363) before
starting optimization work. Changes that need hooks in shared core
directories (`runner/`, `platforms/`, `layers/`, `core/`, `distributed/`,
`offload/`) land first as standalone shared PRs; this directory holds only
Qwen3.8-specific code.
