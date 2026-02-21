#!/usr/bin/env python3
"""CUDA deep learning smoke test with tunable VRAM usage.

This script trains a small CNN on synthetic data to validate that:
1) PyTorch can see CUDA
2) A CUDA training step succeeds
3) VRAM usage can be tuned by arguments
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class TrainConfig:
    steps: int
    batch_size: int
    image_size: int
    num_workers: int
    vram_fraction: float
    buffer_mb: int
    precision: str
    lr: float
    auto_sweep: bool
    sweep_start_mb: int
    sweep_step_mb: int
    sweep_max_mb: int
    train_after_sweep: bool


class TinyCNN(nn.Module):
    def __init__(self, image_size: int, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        flat_size = (image_size // 4) * (image_size // 4) * 128
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_size, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="CUDA deep learning smoke test")
    parser.add_argument("--steps", type=int, default=100, help="training steps")
    parser.add_argument("--batch-size", type=int, default=128, help="mini-batch size")
    parser.add_argument("--image-size", type=int, default=64, help="square image size")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers")
    parser.add_argument(
        "--vram-fraction",
        type=float,
        default=0.9,
        help="set per-process CUDA memory fraction (0.0-1.0)",
    )
    parser.add_argument(
        "--buffer-mb",
        type=int,
        default=0,
        help="reserve this many MB of VRAM as a persistent tensor",
    )
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
        default="fp16",
        help="mixed precision mode (CUDA only)",
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    parser.add_argument(
        "--auto-sweep",
        action="store_true",
        help="find approximate max VRAM buffer size by increasing --buffer-mb until OOM",
    )
    parser.add_argument(
        "--sweep-start-mb",
        type=int,
        default=256,
        help="starting MB for auto sweep",
    )
    parser.add_argument(
        "--sweep-step-mb",
        type=int,
        default=256,
        help="MB increment per sweep step",
    )
    parser.add_argument(
        "--sweep-max-mb",
        type=int,
        default=65536,
        help="hard cap for sweep buffer in MB",
    )
    parser.add_argument(
        "--train-after-sweep",
        action="store_true",
        help="run training after sweep using best successful buffer size",
    )

    args = parser.parse_args()
    return TrainConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers,
        vram_fraction=args.vram_fraction,
        buffer_mb=args.buffer_mb,
        precision=args.precision,
        lr=args.lr,
        auto_sweep=args.auto_sweep,
        sweep_start_mb=args.sweep_start_mb,
        sweep_step_mb=args.sweep_step_mb,
        sweep_max_mb=args.sweep_max_mb,
        train_after_sweep=args.train_after_sweep,
    )


def print_cuda_info(device: torch.device) -> None:
    print("=== Environment ===")
    print(f"torch.__version__      : {torch.__version__}")
    print(f"torch.version.cuda     : {torch.version.cuda}")
    print(f"cuda available         : {torch.cuda.is_available()}")
    print(f"selected device        : {device}")

    if device.type == "cuda":
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        total_gb = props.total_memory / (1024**3)
        print(f"GPU name               : {props.name}")
        print(f"GPU total VRAM         : {total_gb:.2f} GB")
        print(f"cuDNN enabled          : {torch.backends.cudnn.enabled}")


def maybe_set_vram_fraction(device: torch.device, fraction: float) -> None:
    if device.type != "cuda":
        return
    if not (0.0 < fraction <= 1.0):
        raise ValueError("--vram-fraction must be within (0.0, 1.0]")

    if hasattr(torch.cuda, "set_per_process_memory_fraction"):
        dev_index = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(fraction, device=dev_index)
        print(f"Per-process VRAM fraction set to {fraction:.2f}")
    else:
        print("set_per_process_memory_fraction not available in this torch build")


def allocate_vram_buffer(device: torch.device, buffer_mb: int) -> torch.Tensor | None:
    if device.type != "cuda" or buffer_mb <= 0:
        return None

    bytes_target = buffer_mb * 1024 * 1024
    # float32 is 4 bytes
    elems = bytes_target // 4
    tensor = torch.empty(int(elems), dtype=torch.float32, device=device)
    print(f"Reserved ~{buffer_mb} MB VRAM buffer")
    return tensor


def sweep_vram_buffer(cfg: TrainConfig, device: torch.device) -> int:
    if device.type != "cuda":
        raise RuntimeError("Auto sweep requires CUDA")
    if cfg.sweep_start_mb <= 0:
        raise ValueError("--sweep-start-mb must be > 0")
    if cfg.sweep_step_mb <= 0:
        raise ValueError("--sweep-step-mb must be > 0")
    if cfg.sweep_max_mb < cfg.sweep_start_mb:
        raise ValueError("--sweep-max-mb must be >= --sweep-start-mb")

    print("=== VRAM Auto Sweep ===")
    best_ok = 0
    mb = cfg.sweep_start_mb

    while mb <= cfg.sweep_max_mb:
        try:
            t = allocate_vram_buffer(device, mb)
            # Force touch + sync so allocation errors surface immediately.
            assert t is not None
            t.fill_(0.0)
            torch.cuda.synchronize()
            best_ok = mb
            print(f"sweep ok  : {mb} MB")
            del t
            torch.cuda.empty_cache()
            mb += cfg.sweep_step_mb
        except RuntimeError as e:
            msg = str(e).lower()
            is_oom = ("out of memory" in msg) or ("cuda error" in msg)
            if is_oom:
                print(f"sweep stop: failed at {mb} MB ({e.__class__.__name__})")
                break
            raise

    if best_ok == 0:
        raise RuntimeError("Sweep failed at initial size; no successful VRAM buffer found")

    print(f"sweep best successful buffer: {best_ok} MB")
    return best_ok


def build_dataloader(cfg: TrainConfig) -> DataLoader:
    sample_count = max(cfg.batch_size * 8, 1024)
    x = torch.randn(sample_count, 3, cfg.image_size, cfg.image_size)
    y = torch.randint(0, 10, (sample_count,))
    ds = TensorDataset(x, y)

    return DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=True,
    )


def train(cfg: TrainConfig) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print_cuda_info(device)

    if device.type != "cuda":
        raise RuntimeError("CUDA is not available. This smoke test requires a CUDA-enabled PyTorch install.")

    maybe_set_vram_fraction(device, cfg.vram_fraction)

    selected_buffer_mb = cfg.buffer_mb
    if cfg.auto_sweep:
        selected_buffer_mb = sweep_vram_buffer(cfg, device)
        if not cfg.train_after_sweep:
            print("Sweep complete. Use --train-after-sweep to run training automatically.")
            return
        print(f"Training with swept buffer size: {selected_buffer_mb} MB")

    _vram_buffer = allocate_vram_buffer(device, selected_buffer_mb)

    model = TinyCNN(cfg.image_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    criterion = nn.CrossEntropyLoss()
    loader = build_dataloader(cfg)

    if cfg.precision == "fp16":
        autocast_dtype = torch.float16
    elif cfg.precision == "bf16":
        autocast_dtype = torch.bfloat16
    else:
        autocast_dtype = None

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=(cfg.precision == "fp16"))
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=(cfg.precision == "fp16"))

    model.train()
    t0 = time.perf_counter()
    step = 0

    while step < cfg.steps:
        for xb, yb in loader:
            if step >= cfg.steps:
                break

            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            if autocast_dtype is None:
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
            else:
                with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            if step % 10 == 0 or step == cfg.steps - 1:
                torch.cuda.synchronize()
                allocated = torch.cuda.memory_allocated() / (1024**2)
                reserved = torch.cuda.memory_reserved() / (1024**2)
                print(
                    f"step={step:04d} loss={loss.item():.4f} "
                    f"allocated={allocated:.1f}MB reserved={reserved:.1f}MB"
                )

            step += 1

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print("=== Result ===")
    print(f"Completed {cfg.steps} training steps in {dt:.2f}s")
    print("CUDA training smoke test: PASS")


def main() -> None:
    cfg = parse_args()
    train(cfg)


if __name__ == "__main__":
    main()
