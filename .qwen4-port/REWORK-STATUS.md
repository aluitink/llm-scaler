# Qwen4 Port — Patch Rework Status (v0.26.0 → v0.33.0)

Base: vLLM v0.33.0 (has qwen4_exp, pre-v0.34.0 restructure)
Working clone: `.qwen4-port/vllm-v0.33.0/`
Patch: `vllm/patches/vllm_for_multi_arc.patch` (105 files)

## Apply summary (git apply --reject)
- 42 files applied cleanly
- 61 files have rejected hunks (~130 hunks)
- 2 files need relocation:
  - `vllm/kernels/xpu_ops.py` → `vllm/_xpu_ops.py`
  - `vllm/lora/layers/vocal_parallel_embedding.py` → `vllm/lora/layers/vocab_parallel_embedding.py`
- 1 hard-fail: `vllm/transformers_utils/config.py` (needs manual)

## Rejected hunks per file (to resolve)
| Hunks | File | Status |
|-------|------|--------|
| 11 | vllm/v1/attention/backends/flash_attn.py | TODO |
| 10 | vllm/model_executor/models/qwen3_next.py | TODO |
| 9 | vllm/model_executor/models/gemma4.py | TODO |
| 8 | vllm/lora/ops/triton_ops/fused_moe_lora_op.py | TODO |
| 6 | vllm/model_executor/models/qwen3_dflash.py | TODO |
| 5 | vllm/model_executor/models/diffusion_gemma.py | TODO |
| 4 | vllm/v1/worker/gpu_ubatch_wrapper.py | TODO |
| 4 | vllm/lora/punica_wrapper/punica_xpu.py | TODO |
| 3 | vllm/v1/worker/mamba_utils.py | TODO |
| 3 | vllm/v1/worker/gpu/attn_utils.py | TODO |
| 3 | vllm/v1/attention/backends/triton_attn.py | TODO |
| 3 | vllm/v1/attention/backends/gdn_attn.py | TODO |
| 3 | vllm/model_executor/models/registry.py | TODO |
| 3 | vllm/model_executor/models/gemma4_mm.py | TODO |
| 3 | vllm/model_executor/kernels/linear/scaled_mm/xpu.py | TODO |
| 2 | (46 more files, 2 hunks each) | TODO |

## Other patches
- gemma4_graph_scalar.patch: 1 conflict (gemma4.py:1919)
- xpu_memory_accounting.patch: 1 conflict (platforms/xpu.py:91)
- xpu_allreduce_functional.patch: applies cleanly
- vllm_mtp_accepted_count_ownership.patch: 2 conflicts (test + gpu_model_runner.py:1210)

## Process
1. For each .rej file: read the .rej hunks, read the current file at the target
   location, manually apply the patch's intent to the v0.33.0 context.
2. Delete the .rej file when done.
3. After all hunks: `git apply --check` the full patch should pass (or we
   regenerate the patch from the resolved tree).
4. Re-apply the other 4 patches.
5. Build + test.
