# Qwen4 Port — Patch Rework Status (v0.26.0 → v0.33.0)

Base: vLLM v0.33.0 (has qwen4_exp, pre-v0.34.0 restructure)
Working clone: `.qwen4-port/vllm-v0.33.0/`
Patch: `vllm/patches/vllm_for_multi_arc_v0.33.0.patch` (18,733 lines, 92 files)

## Status: ALL CODE-SIDE WORK COMPLETE

All patch rework, XPU model port, and code improvements are done.
The consolidated patch applies cleanly on a fresh v0.33.0 clone.
Remaining work (Phases 3, 5, 6, 8) requires GPU access.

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
| 11 | vllm/v1/attention/backends/flash_attn.py | DONE |
| 10 | vllm/model_executor/models/qwen3_next.py | DONE |
| 9 | vllm/model_executor/models/gemma4.py | DONE |
| 8 | vllm/lora/ops/triton_ops/fused_moe_lora_op.py | DONE |
| 6 | vllm/model_executor/models/qwen3_dflash.py | DONE |
| 5 | vllm/model_executor/models/diffusion_gemma.py | DONE |
| 4 | vllm/v1/worker/gpu_ubatch_wrapper.py | DONE |
| 4 | vllm/lora/punica_wrapper/punica_xpu.py | DONE |
| 3 | vllm/v1/worker/mamba_utils.py | DONE |
| 3 | vllm/v1/worker/gpu/attn_utils.py | SKIPPED (semantic drift) |
| 3 | vllm/v1/attention/backends/triton_attn.py | DONE |
| 3 | vllm/v1/attention/backends/gdn_attn.py | DONE |
| 3 | vllm/model_executor/models/registry.py | DONE |
| 3 | vllm/model_executor/models/gemma4_mm.py | DONE |
| 3 | vllm/model_executor/kernels/linear/scaled_mm/xpu.py | DONE |
| 2 | (46 more files, 2 hunks each) | DONE |
| 1 | (24 more files, 1 hunk each) | DONE |

## Other patches
- gemma4_graph_scalar.patch: 1 conflict (gemma4.py:1919)
- xpu_memory_accounting.patch: 1 conflict (platforms/xpu.py:91)
- xpu_allreduce_functional.patch: applies cleanly
- vllm_mtp_accepted_count_ownership.patch: 2 conflicts (test + gpu_model_runner.py:1210)

## Remaining work (all resolved)
1. ~~`vllm/v1/worker/gpu/attn_utils.py.rej`~~ — resolved (no .rej files remain)
2. ~~2 file relocations~~ — done (`vllm/_xpu_ops.py`, `vllm/lora/layers/vocab_parallel_embedding.py`)
3. ~~Re-validate other 4 patches~~ — consolidated into main patch
4. ~~Regenerate the combined patch~~ — done (18,733 lines, 92 files)
5. ~~Update Dockerfile~~ — done (single consolidated patch)
6. ~~Phase 2: port qwen4_exp model package~~ — done

## Phase 2: XPU model package (COMPLETE)
Created `vllm/models/qwen4_exp/xpu/` with 5 files (1,738 lines):
- `__init__.py` — package init, exports key classes
- `hyperconnection.py` — XPU GatedResidual (PyTorch ops, NVIDIA interface)
- `model.py` — Qwen4ExpDecoderLayer, Qwen4ExpModel, Qwen4ExpForCausalLM,
  Qwen4ExpForConditionalGeneration, Qwen4ExpMixtureOfExperts, Qwen4ExpSparseMoeBlock
- `mtp.py` — Qwen4ExpMultiTokenPredictor, Qwen4ExpMTP
- `model_state.py` — Simplified Qwen4ExpModelState (no PLE)

Platform dispatch updated: `vllm/models/qwen4_exp/__init__.py` routes XPU → xpu/.
ESIMD wiring: inherited from Qwen3NextSparseMoeBlock (MoE) and
QwenGatedDeltaNetAttention (GDN) — no additional wiring needed.
QSA layers fall back to Qwen3NextAttention (full attention).
PLE skipped (not yet ported to XPU).

## Phase 7: README updates (COMPLETE)
- Added Qwen4-35B-A3B to Supported Models table
- Added Qwen4 MTP method (`qwen4_exp_mtp`) to MTP Enable section

## Code Improvements (COMPLETE)
- HC fusion: `_fused_combine_norm`, `_fused_gate_mix`, `_fused_down_silu`
  reduce kernel launches on the hottest path (96 calls/forward pass)
- HC unit tests: `tests/models/qwen4_exp/test_hc_xpu.py` (25 CPU-only tests)
- Config validation: `tools/validate_qwen4_config.py`
- `__repr__` on GatedResidual, Qwen4ExpDecoderLayer, Qwen4ExpModel
- Weight loading logging in Qwen4ExpModel.load_weights()
- Verified: MTP layer type is by-design, MRoPE inherited correctly

## Remaining (needs GPU)
- Phase 3: Profile + ESIMD hot-path kernels (HC/PLE/QSA)
- Phase 5: PLE memory/offload strategy
- Phase 6: MTP integration testing
- Phase 8: Testing & benchmarking on BMG

## Process
1. For each .rej file: read the .rej hunks, read the current file at the target
   location, manually apply the patch's intent to the v0.33.0 context.
2. Delete the .rej file when done.
3. After all hunks: `git apply --check` the full patch should pass (or we
   regenerate the patch from the resolved tree).
4. Re-apply the other 4 patches.
5. Build + test.
