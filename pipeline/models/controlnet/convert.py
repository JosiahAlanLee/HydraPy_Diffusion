#!/usr/bin/env python3
"""Convert Josiah's A1111 ControlNet v1.1 .pth files to diffusers fp16 folders, offline.
The architecture comes from our own SD 1.5 UNet (ControlNetModel.from_unet), so no config is fetched."""
import os, sys, json
os.environ["HF_HUB_OFFLINE"] = "1"
from pathlib import Path
import torch
from diffusers import ControlNetModel, StableDiffusionPipeline
from diffusers.loaders.single_file_utils import convert_controlnet_checkpoint

SRC = Path.home() / "agent-jobs/controlnet-sd15-20261201"
OUT = Path.home() / "clip-diffusion/models/controlnet"
ck = Path.home() / "clip-diffusion/models/sd/KompromatDiffusion_5_8_PerfectDarkness.fp16.safetensors"
pipe = StableDiffusionPipeline.from_single_file(str(ck), torch_dtype=torch.float32, safety_checker=None)
template = ControlNetModel.from_unet(pipe.unet)
cfg = dict(template.config)
del pipe
for pth in sorted(SRC.glob("*.pth")):
    name = pth.stem
    sd = torch.load(pth, map_location="cpu", weights_only=True)
    sd = sd.get("state_dict", sd)
    conv = convert_controlnet_checkpoint(sd, cfg)
    model = ControlNetModel.from_config(cfg)
    missing, unexpected = model.load_state_dict(conv, strict=False)
    model = model.to(torch.float16)
    model.save_pretrained(OUT / name, safe_serialization=True)
    size = sum(f.stat().st_size for f in (OUT / name).glob("*")) / 1e6
    print(f"{name}: {len(conv)} tensors, missing {len(missing)}, unexpected {len(unexpected)} -> {size:.0f} MB", flush=True)
    if missing or unexpected:
        print("   missing:", list(missing)[:5], "unexpected:", list(unexpected)[:5], flush=True)
