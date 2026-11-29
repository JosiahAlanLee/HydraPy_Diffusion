#!/usr/bin/env python3
"""Claude 11-29: before/after numbers. usage: measure.py <outdir>  (runs legacy then patched, numpy path only)"""
import sys, glob, numpy as np
import hydrapy_diffusion_sandwich as S
from PIL import Image
W=S.periodic_bilinear_warp_np; N=16; sz=256; out=sys.argv[1]
for leg in (True, False):
    S.LEGACY=leg; tag="ORIGINAL" if leg else "PATCHED"; print(tag)
    for p in ["vermiculatum_wave","louver_frieze","girih_cuerda","leaded_voronoi"]:
        e=S.ToroidalPreShader(p,sz,N); fr=[e.render_frame(i) for i in range(N)]
        w=[np.abs(W(fr[t-1].srgb_carrier,fr[t].flow_px)-fr[t].srgb_carrier).mean()*255 for t in range(N)]
        u=np.mean([np.abs(fr[t-1].srgb_carrier-fr[t].srgb_carrier).mean()*255 for t in range(1,N)])
        c=fr[1]; gap=255*abs(c.srgb_carrier[c.seam_mask>.8].mean()-c.srgb_carrier[c.seam_mask<.1].mean())
        a=S.build_arg_parser().parse_args(["--preset",p,"--size","256","--frames","16","--no-unet","--out-dir",f"{out}/{tag}/{p}"]+(["--seam-glow","0"]))
        S.run_sandwich_pipeline(a)
        im=[np.asarray(Image.open(f),np.float32) for f in sorted(glob.glob(f"{out}/{tag}/{p}/unet_keyframes/*.png"))]
        d=[np.abs(im[i]-im[(i+1)%N]).mean() for i in range(N)]
        print(f"  {p:18s} flow err in-loop {np.mean(w[1:]):5.2f} (no flow {u:5.2f}) wrap {w[0]:5.2f} | seam-body contrast {gap:5.1f} | dry-run keyframe step median {np.median(d):5.2f} wrap {d[-1]:5.2f} first {d[0]:5.2f}")
    rng=np.random.default_rng(1); eps=rng.standard_normal((128,128,3)).astype(np.float32); e0=eps.copy()
    fl=np.full((128,128,2),[1.37,-0.83],np.float32)
    def hf(e):
        P=np.abs(np.fft.fft2(e[...,0]))**2; f=np.hypot(*np.meshgrid(np.fft.fftfreq(128),np.fft.fftfreq(128)))
        return P[f>0.35].mean()/P[(f>0)&(f<0.15)].mean()
    e1=S.step_advected_noise_np(eps,fl,0.88,rng); c1=np.corrcoef(W(eps,fl).ravel(),e1.ravel())[0,1]
    for i in range(40): eps=S.step_advected_noise_np(eps,fl,0.88,rng)
    from math import erf
    k=float(((eps-eps.mean())**4).mean()/eps.var()**2)
    print(f"  noise after 40 steps: high/low power {hf(eps):.2f} (white = 1.0), std {eps.std():.3f}, kurtosis {k:.2f} (gaussian = 3.0), one-step correlation with carried sheet {c1:.2f}")
    x=np.array([[[0.34,0.29,0.24]],[[0.15,0.14,0.13]]],np.float32); y=S.clamp_midtone_rails_srgb(S.clamp_midtone_rails_srgb(x),32,210)
    print("  stone 0.34 / mortar 0.15 red channel after both clamp passes:", y[:,0,0].round(3))
