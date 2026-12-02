#!/usr/bin/env python3
"""The 2021 (Disco Diffusion v5-style) CLIP-guided sampler, on Apple Silicon, for comparison with the fast
28-step sampler in echevarian_clip_diffusion_mps.py.

Uses guided-diffusion's own DDIM loop with eta (fresh noise every step), Disco's default guidance numbers,
cutn_batches, the overview/inner cut schedule, the secondary model for gradients, and clamp_grad.

    classic_disco.py --prompt "text:1 | other:-0.3" [--init-image sketch.png --skip 0.45] [--tile]
                     [--size 512] [--steps 150] [--eta 0.8] [--seed 0] [--output out/x.png]

Run it through gpu_turn.sh so it has the GPU to itself.
"""
import argparse, json, math, re, sys, time
from pathlib import Path

import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import open_clip
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hpd_device  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
sys.path.insert(0, str(CACHE / "guided-diffusion"))
import guided_diffusion.gaussian_diffusion as gd  # noqa: E402
from guided_diffusion.script_util import create_model_and_diffusion, model_and_diffusion_defaults  # noqa: E402


def _extract_fp32(arr, timesteps, broadcast_shape):
    """guided-diffusion keeps its schedule in float64, which Apple GPUs can't hold: cast on the CPU first."""
    res = torch.from_numpy(np.asarray(arr, dtype=np.float32)).to(timesteps.device)[timesteps]
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)


gd._extract_into_tensor = _extract_fp32
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


# --- Crowson's SecondaryDiffusionImageNet2 (same weights file as the main script) ---
class ConvBlock(nn.Sequential):
    def __init__(self, c_in, c_out):
        super().__init__(nn.Conv2d(c_in, c_out, 3, padding=1), nn.ReLU(inplace=True))


class SkipBlock(nn.Module):
    def __init__(self, main, skip=None):
        super().__init__()
        self.main = nn.Sequential(*main)
        self.skip = skip if skip else nn.Identity()

    def forward(self, x):
        return torch.cat([self.main(x), self.skip(x)], dim=1)


class FourierFeatures(nn.Module):
    def __init__(self, in_features, out_features, std=1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn([out_features // 2, in_features]) * std)

    def forward(self, x):
        f = 2 * math.pi * x @ self.weight.T
        return torch.cat([f.cos(), f.sin()], dim=-1)


class SecondaryDiffusionImageNet2(nn.Module):
    def __init__(self):
        super().__init__()
        c = 64
        cs = [c, c * 2, c * 2, c * 4, c * 4, c * 8]
        self.timestep_embed = FourierFeatures(1, 16)
        self.down = nn.AvgPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.net = nn.Sequential(
            ConvBlock(3 + 16, cs[0]), ConvBlock(cs[0], cs[0]),
            SkipBlock([self.down, ConvBlock(cs[0], cs[1]), ConvBlock(cs[1], cs[1]),
                SkipBlock([self.down, ConvBlock(cs[1], cs[2]), ConvBlock(cs[2], cs[2]),
                    SkipBlock([self.down, ConvBlock(cs[2], cs[3]), ConvBlock(cs[3], cs[3]),
                        SkipBlock([self.down, ConvBlock(cs[3], cs[4]), ConvBlock(cs[4], cs[4]),
                            SkipBlock([self.down, ConvBlock(cs[4], cs[5]), ConvBlock(cs[5], cs[5]),
                                       ConvBlock(cs[5], cs[5]), ConvBlock(cs[5], cs[4]), self.up]),
                            ConvBlock(cs[4] * 2, cs[4]), ConvBlock(cs[4], cs[3]), self.up]),
                        ConvBlock(cs[3] * 2, cs[3]), ConvBlock(cs[3], cs[2]), self.up]),
                    ConvBlock(cs[2] * 2, cs[2]), ConvBlock(cs[2], cs[1]), self.up]),
                ConvBlock(cs[1] * 2, cs[1]), ConvBlock(cs[1], cs[0]), self.up]),
            ConvBlock(cs[0] * 2, cs[0]), nn.Conv2d(cs[0], 3, 3, padding=1))

    def forward(self, x, t):
        te = self.timestep_embed(t[:, None])[..., None, None].expand(-1, -1, x.shape[2], x.shape[3])
        v = self.net(torch.cat([x, te], dim=1))
        a, s = torch.cos(t * math.pi / 2)[:, None, None, None], torch.sin(t * math.pi / 2)[:, None, None, None]
        return x * a - v * s  # pred


class PatchEmbedMatmul(nn.Module):
    """CLIP's patch Conv2d as reshape + matmul: identical maths, avoids a very slow Apple GPU backward path."""
    def __init__(self, conv):
        super().__init__()
        self.p, self.out, self.weight = conv.kernel_size[0], conv.out_channels, conv.weight

    def forward(self, x):
        b, c, h, w = x.shape
        p = self.p
        x = x.reshape(b, c, h // p, p, w // p, p).permute(0, 2, 4, 1, 3, 5).reshape(b, (h // p) * (w // p), c * p * p)
        return (x @ self.weight.reshape(self.out, -1).t().to(x.dtype)).transpose(1, 2).reshape(b, self.out, h // p, w // p)


class Fp16(nn.Module):
    """Run the big UNet under half-precision autocast (no gradients flow through it)."""
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, t, **kw):
        with hpd_device.autocast(x.device):
            return self.m(x, t, **kw).float()


def tileable(model):
    for mod in model.modules():
        if isinstance(mod, nn.Conv2d) and any(p > 0 for p in mod.padding):
            mod.padding_mode = "circular"


def parse_prompts(s):
    out = []
    # "text:weight" per pipe-separated part. A weight ends at the number: anything written after it (for example
    # "smooth:-0.3, seamless tiling texture") is a separate positive prompt, never part of the weighted one.
    # Before 2026-11-29 such parts fell back to weight 1.0, so negative prompts pulled as positives.
    for part in s.split("|"):
        part = part.strip()
        wf = re.match(r"^([-+]?\d+(?:\.\d+)?)\s*:\s*(.+)$", part, re.S)  # weight-first form: "-0.6: text"
        if wf:
            out.append((wf.group(2).strip(), float(wf.group(1))))
            continue
        m = re.match(r"^(.*?):\s*([-+]?\d+(?:\.\d+)?)\s*(?:,\s*(.*))?$", part, re.S)
        if m:
            out.append((m.group(1).strip(), float(m.group(2))))
            if m.group(3) and m.group(3).strip():
                out.append((m.group(3).strip(), 1.0))
        else:
            out.append((part, 1.0))
    return [p for p in out if p[0] and p[1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--init-image")
    ap.add_argument("--skip", type=float, default=0.04, help="fraction of steps skipped (Disco: 10/250 without init)")
    ap.add_argument("--size", type=int, default=512, help="canvas side; 256 uses the 256 model, anything else the 512 model "
                    "(1024 = a 2x2 panel of 512 tiles)")
    ap.add_argument("--symmetry", default="none", choices=["none", "h", "v", "hv", "d4"],
                    help="mirror the canvas during early steps: h=left/right, v=top/bottom, hv=both, d4=both plus diagonal")
    ap.add_argument("--sym-until", type=float, default=0.5,
                    help="fraction of the sampled steps that are symmetrised; after that, detail diverges freely")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--eta", type=float, default=0.8)
    ap.add_argument("--clip-scale", type=float, default=5000)
    ap.add_argument("--range-scale", type=float, default=150)
    ap.add_argument("--tv-scale", type=float, default=0)
    ap.add_argument("--sat-scale", type=float, default=0)
    ap.add_argument("--cutn-batches", type=int, default=4)
    ap.add_argument("--clamp-max", type=float, default=0.05)
    ap.add_argument("--tile", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default="out/classic.png")
    a = ap.parse_args()
    dev = hpd_device.device()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    cfg = model_and_diffusion_defaults()
    cfg.update({"attention_resolutions": "32, 16, 8", "class_cond": False, "diffusion_steps": 1000,
                "rescale_timesteps": True, "timestep_respacing": f"ddim{a.steps}", "image_size": 256 if a.size == 256 else 512,
                "learn_sigma": True, "noise_schedule": "linear", "num_channels": 256, "num_head_channels": 64,
                "num_res_blocks": 2, "resblock_updown": True, "use_fp16": False, "use_scale_shift_norm": True})
    model, diffusion = create_model_and_diffusion(**cfg)
    assert a.size % 64 == 0, "--size must be a multiple of 64"
    ck = "256x256_diffusion_uncond.pt" if a.size == 256 else "512x512_diffusion_uncond_finetune_008100.pt"
    model.load_state_dict(torch.load(CACHE / "models" / ck, map_location="cpu", weights_only=True))
    model.eval().requires_grad_(False).to(dev)
    sec = SecondaryDiffusionImageNet2()
    sec.load_state_dict(torch.load(CACHE / "models/secondary_model_imagenet_2.pth", map_location="cpu", weights_only=True))
    sec.eval().requires_grad_(False).to(dev)
    if a.tile:
        tileable(model); tileable(sec)

    prompts = parse_prompts(a.prompt)
    clips = []
    for arch in ("ViT-B-32", "ViT-B-16"):
        cm, _, _ = open_clip.create_model_and_transforms(arch, pretrained="openai", device=dev, force_quick_gelu=True)
        cm.eval().requires_grad_(False)
        cm.visual.conv1 = PatchEmbedMatmul(cm.visual.conv1)
        with torch.no_grad():
            te = F.normalize(cm.encode_text(open_clip.get_tokenizer(arch)([p[0] for p in prompts]).to(dev)).float(), dim=-1)
        w = torch.tensor([p[1] for p in prompts], device=dev)
        clips.append((cm, te, w / w.abs().sum()))  # Disco normalises weights to sum 1
    mean, std = CLIP_MEAN.to(dev), CLIP_STD.to(dev)
    base = gd.get_named_beta_schedule("linear", 1000)
    sqrt_ab = np.sqrt(np.cumprod(1 - base)).astype(np.float32)

    def cutouts(img01, t_orig):
        """Disco's schedule: more full-frame views early, more detail crops late (indexed by 1000 - t)."""
        k = int(1000 - t_orig)
        n_over, n_inner = (12, 4) if k < 400 else (4, 12)
        gray_p = 0.2 if k < 400 else 0.0
        if a.tile:
            img01 = torch.roll(img01, shifts=(int(rng.integers(img01.shape[2])), int(rng.integers(img01.shape[3]))),
                               dims=(2, 3))
        side = img01.shape[2]
        full = F.interpolate(img01, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
        cuts = []
        for i in range(n_over):
            c = full
            if i % 2:
                c = torch.flip(c, dims=[3])
            if rng.random() < gray_p:
                c = c.mean(1, keepdim=True).expand_as(c)
            cuts.append(c)
        min_size = min(side, 224)
        for _ in range(n_inner):
            s = int(rng.random() * (side - min_size) + min_size)
            ox, oy = int(rng.integers(0, side - s + 1)), int(rng.integers(0, side - s + 1))
            c = F.interpolate(img01[:, :, oy:oy + s, ox:ox + s], size=(224, 224), mode="bilinear",
                              align_corners=False, antialias=True)
            if rng.random() < gray_p:
                c = c.mean(1, keepdim=True).expand_as(c)
            cuts.append(c)
        return (torch.cat(cuts) - mean) / std

    def sph(x, y):
        return (F.normalize(x, dim=-1) - F.normalize(y, dim=-1)).norm(dim=-1).div(2).arcsin().pow(2).mul(2)

    def cond_fn(x, t, y=None):
        t_orig = float(t[0])  # guided-diffusion hands cond_fn the original 0..999 timestep
        alpha = float(sqrt_ab[int(round(t_orig))])
        sigma = math.sqrt(max(1 - alpha * alpha, 0.0))
        with torch.enable_grad():
            x = x.detach().requires_grad_()
            cos_t = torch.tensor([math.atan2(sigma, alpha) * 2 / math.pi], device=dev)
            pred = sec(x, cos_t)
            x_in = pred * sigma + x * (1 - sigma)
            g = torch.zeros_like(x_in)
            for cm, te, w in clips:
                for _ in range(a.cutn_batches):
                    with hpd_device.autocast(dev):
                        emb = cm.encode_image(cutouts(x_in.add(1).div(2).clamp(0, 1), t_orig)).float()
                    loss = (sph(emb.unsqueeze(1), te.unsqueeze(0)) * w).sum(-1).mean()
                    g = g + torch.autograd.grad(loss * a.clip_scale, x_in, retain_graph=True)[0] / a.cutn_batches
            # Losses on the blended image x_in flow back through x_in; the range loss is on the secondary model's
            # prediction, which sits upstream of x_in, so its gradient is taken straight to x.
            if a.tv_scale:
                d = F.pad(x_in, (0, 1, 0, 1), "replicate")
                tv = ((d[..., :-1, 1:] - d[..., :-1, :-1]).pow(2) + (d[..., 1:, :-1] - d[..., :-1, :-1]).pow(2)).mean()
                g = g + torch.autograd.grad(tv * a.tv_scale, x_in, retain_graph=True)[0]
            if a.sat_scale:
                sat = (x_in - x_in.clamp(-1, 1)).abs().mean()
                g = g + torch.autograd.grad(sat * a.sat_scale, x_in, retain_graph=True)[0]
            if torch.isnan(g).any():
                return torch.zeros_like(x)
            grad = -torch.autograd.grad(x_in, x, g, retain_graph=True)[0]
            if a.range_scale:
                rng_loss = (pred - pred.clamp(-1, 1)).pow(2).mean() * a.range_scale
                grad = grad - torch.autograd.grad(rng_loss, x)[0]
        mag = grad.square().mean().sqrt()
        return grad * mag.clamp(max=a.clamp_max) / mag  # Disco's clamp_grad

    init = None
    if a.init_image:
        im = Image.open(a.init_image).convert("RGB").resize((a.size, a.size), Image.LANCZOS)
        init = torch.from_numpy(np.asarray(im, np.float32) / 127.5 - 1).permute(2, 0, 1)[None].to(dev)
    skip = int(round(a.skip * a.steps))
    sym_steps = int(round(a.sym_until * (a.steps - skip))) if a.symmetry != "none" else 0

    def symmetrise(x):
        """Copy one fundamental region onto the rest (keeps noise statistics, unlike averaging)."""
        h, w = x.shape[2], x.shape[3]
        if a.symmetry == "d4":  # top-left quadrant made transpose-symmetric, then mirrored out
            q = x[:, :, :h // 2, :w // 2]
            low = torch.tril(torch.ones(h // 2, w // 2, device=x.device, dtype=torch.bool))
            q = torch.where(low, q, q.transpose(2, 3))
            top = torch.cat([q, torch.flip(q, dims=[3])], 3)
            return torch.cat([top, torch.flip(top, dims=[2])], 2)
        x = x.clone()
        if a.symmetry in ("h", "hv"):
            x[..., w // 2:] = torch.flip(x[..., :w // 2], dims=[3])
        if a.symmetry in ("v", "hv"):
            x[..., h // 2:, :] = torch.flip(x[..., :h // 2, :], dims=[2])
        return x
    t0 = time.time()
    sample = None
    for i, sample in enumerate(diffusion.ddim_sample_loop_progressive(
            Fp16(model), (1, 3, a.size, a.size), clip_denoised=False, cond_fn=cond_fn, progress=False,
            eta=a.eta, skip_timesteps=skip, init_image=init, randomize_class=False, model_kwargs={})):
        if i < sym_steps:  # the loop reads sample["sample"] back as the next step's input
            sample["sample"] = symmetrise(sample["sample"])
        if i % 10 == 0:
            print(f"\r  step {i + 1}/{a.steps - skip}  {time.time() - t0:5.0f}s", end="", flush=True)
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()
    el = time.time() - t0
    img = sample["pred_xstart"][0].clamp(-1, 1).add(1).mul(127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(out)
    out.with_suffix(".json").write_text(json.dumps({**vars(a), "elapsed_seconds": round(el, 1)}, indent=2))
    print(f"\n[done] Saved {out} in {el:.1f}s ({(a.steps - skip)} steps, {el / max(a.steps - skip, 1):.2f} s/step)")


if __name__ == "__main__":
    main()
