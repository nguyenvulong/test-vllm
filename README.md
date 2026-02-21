# CUDA + vLLM Smoke Tests

This repository is now focused on two scripts:
- `cuda_train_smoke.py`: CUDA training-path smoke test
- `vllm_chat_smoke.py`: turn-based interactive vLLM chat CLI

## 1) Machine Info

Environment snapshot from this setup:
- Python: `3.13.5`
- GPU: `NVIDIA GeForce RTX 2080 Ti`
- VRAM: `11 GB`
- Compute capability: `7.5` (Turing)
- CUDA runtime via torch: `12.8`
- Torch: `2.9.1+cu128`
- vLLM: `0.15.1`

## 2) Script Usage Guidelines

### A) CUDA training smoke test
Use this to validate end-to-end CUDA training (forward + backward + optimizer) and VRAM behavior.

Basic run:
```bash
.venv/bin/python cuda_train_smoke.py
```

Recommended run (this GPU):
```bash
.venv/bin/python cuda_train_smoke.py \
  --precision fp16 \
  --vram-fraction 0.9 \
  --steps 100 \
  --batch-size 128
```

Useful knobs:
- `--vram-fraction`: cap per-process GPU allocator fraction
- `--buffer-mb`: reserve persistent VRAM buffer
- `--auto-sweep`: find approximate max reservable VRAM buffer before OOM
- `--train-after-sweep`: run training after sweep with best successful buffer

### B) Turn-based vLLM chat CLI
Use this for interactive chat-style inference with conversation history and chat template rendering.

Basic run:
```bash
.venv/bin/python vllm_chat_smoke.py
```

Recommended run (this GPU):
```bash
.venv/bin/python vllm_chat_smoke.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --dtype half \
  --gpu-memory-utilization 0.85 \
  --max-model-len 2048 \
  --max-num-seqs 1 \
  --swap-space 1
```

In-chat commands:
- `/exit` or `/quit`: leave chat
- `/reset`: clear conversation and keep current system prompt
- `/system <text>`: change system prompt and reset conversation

If you hit OOM in vLLM, tune in this order:
1. lower `--max-model-len`
2. lower `--max-num-seqs`
3. lower `--gpu-memory-utilization`
4. switch to a smaller model

## 3) Log Analysis Reference

### Torch version changed after installing vLLM
Observed pattern: torch moved from a newer build to `2.9.1+cu128` when installing `vllm`.

Meaning:
- Dependency resolver selected a compatible torch build for current vLLM/python wheels.
- This is expected behavior.

Recommendation:
- Keep separate virtual environments for training and vLLM if you want strict version isolation.

### BF16 fallback warning on RTX 2080 Ti
Typical warning: BF16 unsupported on compute capability `7.5`, fallback to FP16.

Meaning:
- Turing GPUs do not provide native BF16 support.
- vLLM fallback is expected and safe.

Recommendation:
- Pass `--dtype half` to reduce noise and match hardware.

### FlashAttention-2 unsupported warning
Typical warning: FA2 requires compute capability >= 8.0.

Meaning:
- RTX 2080 Ti (SM75) cannot use FA2.
- vLLM will pick an alternative attention backend.

Recommendation:
- No action required.

### `Using FLASHINFER attention backend`
Meaning:
- Informational backend selection line.
- Not an error.

### Long engine init time vs shorter internal core init
Observed pattern: script-level init can be much longer than one internal init log.

Meaning:
- Script timing may include tokenizer/model cache checks, process startup, CUDA setup, and other overhead.
- Internal engine/core timing only measures a subset of startup.

Recommendation:
- Compare warm vs cold starts before diagnosing performance issues.

### Swap-space warning
Typical warning: configured swap space is large relative to host RAM.

Meaning:
- High swap-space can pressure host memory on low-RAM machines.

Recommendation:
- Keep `--swap-space 1` on this setup.

### NCCL `destroy_process_group` warning at exit
Meaning:
- Distributed/NCCL resources were not cleaned before interpreter exit.
- Often harmless in smoke tests.

Recommendation:
- Ensure scripts do best-effort teardown (already handled in current scripts).

## 4) Current Repo Layout

- `cuda_train_smoke.py`
- `vllm_chat_smoke.py`
- `README.md`
- `pyproject.toml`
- `uv.lock`
