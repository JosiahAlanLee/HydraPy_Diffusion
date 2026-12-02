"""One place to choose the torch device, autocast and VAE precision for the whole pipeline.

    HPD_DEVICE=cuda|mps|cpu|cuda:1    force a device (default: cuda > mps > cpu)
    HPD_VAE_FP32=1                    keep the VAE in fp32 on CUDA too

MPS (Apple Silicon) keeps the VAE in fp32 (fp16 gave NaNs and banding there); CUDA runs it in fp16 unless told not to.
CPU is for tests only: the SD core's fp16 UNet is not meant to run there.
"""
import contextlib
import os

import torch


def device():
    want = os.environ.get("HPD_DEVICE", "").strip().lower()
    if want:
        return torch.device(want)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(dev, dtype=torch.float16):
    """Half-precision autocast on a GPU (cuda or mps); a no-op context on CPU."""
    dev = torch.device(dev)
    if dev.type in ("cuda", "mps"):
        return torch.autocast(dev.type, dtype=dtype)
    return contextlib.nullcontext()


def vae_dtype(dev):
    dev = torch.device(dev)
    if dev.type == "cuda" and os.environ.get("HPD_VAE_FP32", "") not in ("1", "true", "yes"):
        return torch.float16
    return torch.float32
