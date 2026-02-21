#!/usr/bin/env python3
"""Interactive turn-based chat CLI powered by local vLLM."""

from __future__ import annotations

import argparse
import gc
import sys
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class ChatConfig:
    model: str
    system: str
    max_tokens: int
    temperature: float
    top_p: float
    dtype: str
    gpu_memory_utilization: float
    max_model_len: int
    max_num_seqs: int
    tensor_parallel_size: int
    swap_space: int
    enforce_eager: bool
    trust_remote_code: bool
    seed: int


def parse_args() -> ChatConfig:
    parser = argparse.ArgumentParser(description="Turn-based CLI chat served by vLLM")
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Hugging Face model id (chat/instruct model recommended)",
    )
    parser.add_argument(
        "--system",
        type=str,
        default="You are a concise and helpful assistant.",
        help="Initial system prompt",
    )
    parser.add_argument("--max-tokens", type=int, default=512, help="Max new tokens per assistant turn")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=0.95, help="Nucleus sampling top-p")
    parser.add_argument(
        "--dtype",
        choices=["auto", "half", "bfloat16", "float"],
        default="auto",
        help="weights/compute dtype hint for vLLM",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.85,
        help="fraction of GPU memory vLLM may reserve (0,1]",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=2048,
        help="maximum context length used for KV cache sizing",
    )
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=1,
        help="max concurrent sequences; lower value reduces memory pressure",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="number of GPUs used for tensor parallelism",
    )
    parser.add_argument(
        "--swap-space",
        type=int,
        default=1,
        help="CPU swap space in GiB for request overflow",
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="disable CUDA graph capture (useful for debugging)",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="allow custom model code from Hugging Face repos",
    )
    parser.add_argument("--seed", type=int, default=7, help="random seed")
    args = parser.parse_args()

    if not (0.0 < args.gpu_memory_utilization <= 1.0):
        parser.error("--gpu-memory-utilization must be in (0.0, 1.0]")
    if args.max_model_len <= 0:
        parser.error("--max-model-len must be > 0")
    if args.max_num_seqs <= 0:
        parser.error("--max-num-seqs must be > 0")
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be > 0")

    return ChatConfig(
        model=args.model,
        system=args.system,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        dtype=args.dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        tensor_parallel_size=args.tensor_parallel_size,
        swap_space=args.swap_space,
        enforce_eager=args.enforce_eager,
        trust_remote_code=args.trust_remote_code,
        seed=args.seed,
    )


def render_chat_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    lines = [f"{m['role'].capitalize()}: {m['content']}" for m in messages]
    lines.append("Assistant:")
    return "\n".join(lines)


def run_chat(cfg: ChatConfig) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. vLLM CLI chat requires a CUDA-capable setup.")

    try:
        from vllm import LLM, SamplingParams
    except Exception as exc:
        raise RuntimeError("Could not import vllm. Install it with: uv pip install -U vllm") from exc

    llm = None
    try:
        llm = LLM(
            model=cfg.model,
            dtype=cfg.dtype,
            gpu_memory_utilization=cfg.gpu_memory_utilization,
            max_model_len=cfg.max_model_len,
            max_num_seqs=cfg.max_num_seqs,
            tensor_parallel_size=cfg.tensor_parallel_size,
            swap_space=cfg.swap_space,
            enforce_eager=cfg.enforce_eager,
            trust_remote_code=cfg.trust_remote_code,
            seed=cfg.seed,
        )
        tokenizer = llm.get_tokenizer()
        sampling = SamplingParams(
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_tokens=cfg.max_tokens,
        )

        messages: list[dict[str, str]] = [{"role": "system", "content": cfg.system}]
        print(f"Loaded model: {cfg.model}")
        print("Commands: /exit, /quit, /reset, /system <new system prompt>")

        while True:
            try:
                user_text = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break

            if not user_text:
                continue
            if user_text in {"/exit", "/quit"}:
                break
            if user_text == "/reset":
                messages = [{"role": "system", "content": cfg.system}]
                print("Conversation reset.")
                continue
            if user_text.startswith("/system "):
                cfg.system = user_text.removeprefix("/system ").strip() or cfg.system
                messages = [{"role": "system", "content": cfg.system}]
                print("System prompt updated and conversation reset.")
                continue

            messages.append({"role": "user", "content": user_text})
            prompt = render_chat_prompt(tokenizer, messages)
            outputs = llm.generate([prompt], sampling_params=sampling, use_tqdm=False)
            assistant_text = outputs[0].outputs[0].text.strip()
            messages.append({"role": "assistant", "content": assistant_text})
            print(f"Assistant: {assistant_text}")
    finally:
        if llm is not None:
            del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def main() -> None:
    cfg = parse_args()
    run_chat(cfg)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
