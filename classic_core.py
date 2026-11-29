"""The classic 2021 sampler (classic_disco.py) as a reusable, frame-coherent keyframe renderer.

Models load once. Each keyframe is rendered with:
  - the starting noise AND every DDIM step's eta noise supplied by the caller (so they can be pinned to the
    material and move with it, instead of being redrawn per frame, which is what makes diffusion animation boil);
  - CLIP cutouts drawn from a generator reset to the same seed every frame (guidance doesn't jitter);
  - the classic guidance: secondary model, two CLIP models, range loss, clamp_grad, tiling, prompt weights.
Nothing in classic_disco.py is changed; its helpers are imported.
"""
import contextlib, math, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import open_clip

sys.path.insert(0, str(Path(__file__).resolve().parent))
import classic_disco as cd  # noqa: E402  (also applies the float32 schedule fix)


@contextlib.contextmanager
def supplied_step_noise(queue):
    """guided-diffusion's ddim_sample draws its eta noise with torch.randn_like; hand it ours, in order."""
    orig = torch.randn_like

    def take(x, *a, **k):
        if queue and tuple(queue[0].shape) == tuple(x.shape):
            return queue.pop(0).to(device=x.device, dtype=x.dtype)
        return orig(x, *a, **k)
    torch.randn_like = take
    try:
        yield
    finally:
        torch.randn_like = orig


class ClassicCore:
    def __init__(self, size=256, prompt="", steps=100, skip=0.55, eta=0.8, clip_scale=5000.0, range_scale=150.0,
                 cutn_batches=2, clamp_max=0.05, seed=0, tile=True, device=None):
        self.size, self.steps, self.eta, self.seed = size, steps, eta, seed
        self.skip_steps = int(round(skip * steps))
        self.dev = dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "mps")
        cd.AC_DEV = dev.type  # Claude 11-29: cuda or mps
        need = [cd.CACHE / "models" / ("256x256_diffusion_uncond.pt" if size == 256 else "512x512_diffusion_uncond_finetune_008100.pt"),
                cd.CACHE / "models" / "secondary_model_imagenet_2.pth"]
        missing = [str(p) for p in need if not p.exists()]
        if missing:
            raise FileNotFoundError("classic core needs: " + ", ".join(missing))
        cfg = cd.model_and_diffusion_defaults()
        cfg.update({"attention_resolutions": "32, 16, 8", "class_cond": False, "diffusion_steps": 1000,
                    "rescale_timesteps": True, "timestep_respacing": f"ddim{steps}",
                    "image_size": 256 if size == 256 else 512, "learn_sigma": True, "noise_schedule": "linear",
                    "num_channels": 256, "num_head_channels": 64, "num_res_blocks": 2, "resblock_updown": True,
                    "use_fp16": False, "use_scale_shift_norm": True})
        model, self.diffusion = cd.create_model_and_diffusion(**cfg)
        ck = "256x256_diffusion_uncond.pt" if size == 256 else "512x512_diffusion_uncond_finetune_008100.pt"
        model.load_state_dict(torch.load(cd.CACHE / "models" / ck, map_location="cpu", weights_only=True))
        model.eval().requires_grad_(False).to(dev)
        sec = cd.SecondaryDiffusionImageNet2()
        sec.load_state_dict(torch.load(cd.CACHE / "models/secondary_model_imagenet_2.pth", map_location="cpu",
                                       weights_only=True))
        sec.eval().requires_grad_(False).to(dev)
        if tile:
            cd.tileable(model); cd.tileable(sec)
        self.model, self.sec, self.tile = cd.Fp16(model), sec, tile
        prompts = cd.parse_prompts(prompt)
        self.clips = []
        for arch in ("ViT-B-32", "ViT-B-16"):
            cm, _, _ = open_clip.create_model_and_transforms(arch, pretrained="openai", device=dev, force_quick_gelu=True)
            cm.eval().requires_grad_(False)
            cm.visual.conv1 = cd.PatchEmbedMatmul(cm.visual.conv1)
            with torch.no_grad():
                te = F.normalize(cm.encode_text(open_clip.get_tokenizer(arch)([p[0] for p in prompts]).to(dev)).float(), dim=-1)
            w = torch.tensor([p[1] for p in prompts], device=dev)
            self.clips.append((cm, te, w / w.abs().sum()))
        self.mean, self.std = cd.CLIP_MEAN.to(dev), cd.CLIP_STD.to(dev)
        base = cd.gd.get_named_beta_schedule("linear", 1000)
        self.sqrt_ab = np.sqrt(np.cumprod(1 - base)).astype(np.float32)
        self.clip_scale, self.range_scale, self.cutn_batches, self.clamp_max = clip_scale, range_scale, cutn_batches, clamp_max
        self.n_active = steps - self.skip_steps  # DDIM steps actually run per keyframe

    # --- the classic guidance, as in classic_disco.py -------------------------------------------------------------
    def _cutouts(self, img01, t_orig, rng):
        k = int(1000 - t_orig)
        n_over, n_inner = (12, 4) if k < 400 else (4, 12)
        gray_p = 0.2 if k < 400 else 0.0
        if self.tile:
            img01 = torch.roll(img01, shifts=(int(rng.integers(img01.shape[2])), int(rng.integers(img01.shape[3]))), dims=(2, 3))
        side = img01.shape[2]
        full = F.interpolate(img01, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
        cuts = []
        for i in range(n_over):
            c = torch.flip(full, dims=[3]) if i % 2 else full
            if rng.random() < gray_p:
                c = c.mean(1, keepdim=True).expand_as(c)
            cuts.append(c)
        min_size = min(side, 224)
        for _ in range(n_inner):
            s = int(rng.random() * (side - min_size) + min_size)
            ox, oy = int(rng.integers(0, side - s + 1)), int(rng.integers(0, side - s + 1))
            c = F.interpolate(img01[:, :, oy:oy + s, ox:ox + s], size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
            if rng.random() < gray_p:
                c = c.mean(1, keepdim=True).expand_as(c)
            cuts.append(c)
        return (torch.cat(cuts) - self.mean) / self.std

    @staticmethod
    def _sph(x, y):
        return (F.normalize(x, dim=-1) - F.normalize(y, dim=-1)).norm(dim=-1).div(2).arcsin().pow(2).mul(2)

    def _cond_fn(self, rng):
        def cond_fn(x, t, y=None):
            t_orig = float(t[0])
            alpha = float(self.sqrt_ab[int(round(t_orig))])
            sigma = math.sqrt(max(1 - alpha * alpha, 0.0))
            with torch.enable_grad():
                x = x.detach().requires_grad_()
                cos_t = torch.tensor([math.atan2(sigma, alpha) * 2 / math.pi], device=self.dev)
                pred = self.sec(x, cos_t)
                x_in = pred * sigma + x * (1 - sigma)
                g = torch.zeros_like(x_in)
                for cm, te, w in self.clips:
                    for _ in range(self.cutn_batches):
                        with torch.autocast(self.dev.type, dtype=torch.float16):
                            emb = cm.encode_image(self._cutouts(x_in.add(1).div(2).clamp(0, 1), t_orig, rng)).float()
                        loss = (self._sph(emb.unsqueeze(1), te.unsqueeze(0)) * w).sum(-1).mean()
                        g = g + torch.autograd.grad(loss * self.clip_scale, x_in, retain_graph=True)[0] / self.cutn_batches
                if torch.isnan(g).any():
                    return torch.zeros_like(x)
                grad = -torch.autograd.grad(x_in, x, g, retain_graph=True)[0]
                if self.range_scale:
                    grad = grad - torch.autograd.grad((pred - pred.clamp(-1, 1)).pow(2).mean() * self.range_scale, x)[0]
            mag = grad.square().mean().sqrt()
            return grad * mag.clamp(max=self.clamp_max) / mag
        return cond_fn

    # --- one keyframe ---------------------------------------------------------------------------------------------
    def render(self, init01, init_noise, step_noises):
        """init01: HxWx3 in 0..1. init_noise: HxWx3 N(0,1). step_noises: list of HxWx3 N(0,1), one per active step
        (the last step adds no noise, so n_active - 1 are used). Returns HxWx3 in 0..1."""
        to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)[None], dtype=np.float32)).to(self.dev)
        init = to_t(init01 * 2 - 1)
        queue = [to_t(n) for n in step_noises]
        rng = np.random.default_rng(self.seed)  # same cutout sequence every frame
        sample = None
        with supplied_step_noise(queue):
            for sample in self.diffusion.ddim_sample_loop_progressive(
                    self.model, (1, 3, self.size, self.size), noise=to_t(init_noise), clip_denoised=False,
                    cond_fn=self._cond_fn(rng), progress=False, eta=self.eta, skip_timesteps=self.skip_steps,
                    init_image=init, randomize_class=False, model_kwargs={}):
                pass
        return sample["pred_xstart"][0].clamp(-1, 1).add(1).div(2).permute(1, 2, 0).float().cpu().numpy()
