#!/usr/bin/env python3
# Claude 12-03: labelled mix-variant dataset for Inkling's ears (Mac request; Josiah: "train it to be an audio engineer").
# Per source: consecutive 30 s windows (a last partial window kept only if >= 10 s). Per window: the original + VARIANTS processed
# copies, each with 1-3 distinct treatments drawn at random (seeded per window, so every variant is reproducible from mix.jsonl).
# Processing is stereo at 48 kHz; measurements are taken on the processed stereo window; MERT gets the processed window as 24 kHz mono
# (the same recipe as caption_feats.py / listen_feats.py: MERT-v1-330M fp16, mean of hidden layers 6..18, 8 contiguous segments).
# NOTE: MERT hears mono, so stereo-width treatments change only the measurements, not the features. No processed audio is written.
# usage: python -P mix_feats.py OUTDIR
import os, sys, json, subprocess, time, glob, zlib
import numpy as np, torch
from scipy.signal import sosfilt, butter, resample_poly
os.environ.setdefault('HF_HUB_OFFLINE', '1')
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/claude-1000/mixtest"; os.makedirs(OUT, exist_ok=True)
SR, MSR, K, SEG, VARIANTS = 48000, 24000, 8, 30.0, 12
MARKER = os.path.expanduser('~/dev/shared/PLAYTEST-IN-PROGRESS')
E = os.path.expanduser('~/dev/shared/claude/engine')
L = f'{E}/inkling-loop'

SOURCES = [('inkling', 'rust_gantry', 'r1', f'{L}/inkling-gantry/wav/inkrust_gantry.wav'),
           ('inkling', 'rust_gantry', 'r2b', f'{L}/inkling-gantry-r2b/wav/inkrust_gantry.wav'),
           ('inkling', 'iron_weir', 'r1', f'{L}/inkling-pair2/wav/inkiron_weir.wav'),
           ('inkling', 'salt_furnace', 'r1', f'{L}/inkling-pair2/wav/inksalt_furnace.wav')]
for v, d in (('r1', 'inkling-r1'), ('r2', 'inkling-r2'), ('r3_as_delivered', 'inkling-r3-asdelivered'), ('r3_on_r2', 'inkling-r3-on-r2')):
    SOURCES += [('inkling', 'cold_relay', v, f'{L}/{d}/wav/inkcold_relay.wav'), ('inkling', 'ash_signal', v, f'{L}/{d}/wav/inkash_signal.wav')]
for r in ('run1', 'run2', 'run3'):
    for f in sorted(glob.glob(f'{L}/{r}/wav/ink0*.wav')):
        SOURCES.append(('neon_example', os.path.basename(f)[:-4], r, f))
SOURCES += [('carbon', 'breakvault', 'r1', f'{E}/breakvault-build/musika_breakvault.wav'),
            ('carbon', 'breakvault', 'r2', f'{E}/breakvault-build/r2/musika_breakvault_r2.wav'),
            ('carbon', 'breakvault', 'r3', f'{E}/breakvault-build/r3/musika_breakvault_r3.wav'),
            ('carbon', 'musika_rave_take002', 'r1', f'{E}/musika-rave-5min/musika_rave_take002.wav'),
            ('carbon', 'musika_rave_take003', 'r1', f'{E}/musika-rave-take003/musika_rave_take003.wav'),
            ('carbon', 'musika_rave_s1805795827', 'r1', f'{E}/musika-rave-s1805795827/musika_rave_s1805795827.wav'),
            ('carbon', 'musika_rave_s1354403629', 'r1', f'{E}/musika-rave-s1354403629/musika_rave_s1354403629.wav')]

def decode(p):   # stereo f32 at 48 kHz
    b = subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-ac', '2', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True).stdout
    return np.frombuffer(b, np.float32).reshape(-1, 2).astype(np.float64)

# ---- RBJ biquads ----
def biquad(kind, f0, gain_db=0.0, q=0.707):
    A = 10 ** (gain_db / 40); w = 2 * np.pi * f0 / SR; c, s = np.cos(w), np.sin(w); al = s / (2 * q)
    if kind == 'peak':
        b = [1 + al * A, -2 * c, 1 - al * A]; a = [1 + al / A, -2 * c, 1 - al / A]
    elif kind == 'lowshelf':
        sq = 2 * np.sqrt(A) * al
        b = [A * ((A + 1) - (A - 1) * c + sq), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - sq)]
        a = [(A + 1) + (A - 1) * c + sq, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - sq]
    elif kind == 'highshelf':
        sq = 2 * np.sqrt(A) * al
        b = [A * ((A + 1) + (A - 1) * c + sq), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - sq)]
        a = [(A + 1) - (A - 1) * c + sq, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - sq]
    b, a = np.array(b) / a[0], np.array(a) / a[0]
    return np.array([[b[0], b[1], b[2], 1.0, a[1], a[2]]])

def filt(x, sos): return np.stack([sosfilt(sos, x[:, 0]), sosfilt(sos, x[:, 1])], 1)

def env(x, att, rel, rate):   # peak envelope follower at frame rate `rate` (Hz)
    a1, r1 = np.exp(-1 / (att * rate)), np.exp(-1 / (rel * rate)); e = np.empty_like(x); v = 0.0
    for i, s in enumerate(x):
        v = (a1 if s > v else r1) * (v - s) + s; e[i] = v
    return e

def treat(x, kind, rng):
    p = {'kind': kind}
    if kind == 'high_shelf':
        g = float(rng.choice([-9, -5, 5, 9])); p.update(freq_hz=4000, gain_db=g); return filt(x, biquad('highshelf', 4000, g)), p
    if kind == 'resonant_peak':
        g = round(float(rng.uniform(8, 14)), 1); f = round(float(np.exp(rng.uniform(np.log(2500), np.log(9000))))); p.update(freq_hz=f, gain_db=g, q=6.0)
        return filt(x, biquad('peak', f, g, 6.0)), p
    if kind == 'low_shelf':
        g = float(rng.choice([-9, -5, 5, 9])); p.update(freq_hz=90, gain_db=g); return filt(x, biquad('lowshelf', 90, g)), p
    if kind == 'mid_eq':
        g = round(float(rng.uniform(-8, 6)), 1); f = round(float(np.exp(rng.uniform(np.log(300), np.log(2000))))); p.update(freq_hz=f, gain_db=g, q=1.0)
        return filt(x, biquad('peak', f, g, 1.0)), p
    if kind == 'width':
        m = str(rng.choice(['mono', 'side_x0.5', 'side_x1.8'])); k = {'mono': 0.0, 'side_x0.5': 0.5, 'side_x1.8': 1.8}[m]; p.update(mode=m)
        M, S = (x[:, 0] + x[:, 1]) / 2, (x[:, 0] - x[:, 1]) / 2 * k; return np.stack([M + S, M - S], 1), p
    if kind == 'crush':   # look-ahead peak compressor (catches transients) + make-up to the original peak = crushed dynamics
        thr = round(float(rng.uniform(-30, -20)), 1); ratio = 10.0; p.update(threshold_db_below_peak=thr, ratio=ratio, lookahead_ms=5, release_ms=60)
        from scipy.ndimage import maximum_filter1d
        pk = np.abs(x).max() + 1e-9; fr = 48; mono = np.abs(x).max(1); nfr = len(mono) // fr
        lv = maximum_filter1d(mono[: nfr * fr].reshape(-1, fr).max(1), size=11)   # +-5 ms around each 1 ms frame
        r1 = np.exp(-1 / (0.06 * 1000)); e = np.empty_like(lv); v = 0.0
        for i, q in enumerate(lv): v = q if q > v else r1 * v + (1 - r1) * q; e[i] = v
        e = np.pad(np.repeat(e, fr), (0, len(mono) - nfr * fr), mode='edge')
        over = np.maximum(0, 20 * np.log10(e / pk + 1e-9) - thr); g = 10 ** (-(over - over / ratio) / 20)
        y = x * g[:, None]; y *= pk / (np.abs(y).max() + 1e-9)
        return y, p
    if kind == 'soft_clip':
        drive = round(float(rng.uniform(6, 18)), 1); p.update(drive_db=drive, curve='tanh')
        r0 = np.sqrt((x ** 2).mean()) + 1e-12; y = np.tanh(x * 10 ** (drive / 20)); y *= r0 / (np.sqrt((y ** 2).mean()) + 1e-12); return y, p
    if kind == 'lowpass':
        f = round(float(rng.uniform(3000, 6000))); p.update(freq_hz=f, order=4); return filt(x, butter(4, f, 'lowpass', fs=SR, output='sos')), p
    raise ValueError(kind)

KINDS = ['high_shelf', 'resonant_peak', 'low_shelf', 'mid_eq', 'width', 'crush', 'soft_clip', 'lowpass']

# ---- measurements ----
KW = np.vstack([biquad('highshelf', 1681.97, 3.99984, 0.7071752), butter(2, 38.13, 'highpass', fs=SR, output='sos')])   # BS.1770 K-weighting (approx.)
def lufs(x):
    y = filt(x, KW); blk, hop = int(0.4 * SR), int(0.1 * SR)
    z = np.array([(y[i:i + blk] ** 2).mean(0).sum() for i in range(0, len(y) - blk + 1, hop)]) + 1e-12
    l = -0.691 + 10 * np.log10(z); z1 = z[l > -70]
    if not len(z1): return -70.0
    rel = -0.691 + 10 * np.log10(z1.mean()) - 10; z2 = z1[(-0.691 + 10 * np.log10(z1)) > rel]
    return float(-0.691 + 10 * np.log10(z2.mean())) if len(z2) else -70.0

def steady_hf_s(m):   # comfort_check.py's steady high-tone measure (narrow peak >= 15 dB over its neighbourhood, > 3 kHz), vectorised
    n, hop = 2048, 512; w = np.hanning(n)
    S = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(m, n)[::hop] * w, axis=1)) ** 2
    f = np.fft.rfftfreq(n, 1 / SR); L_ = 10 * np.log10(S + 1e-12); k = 9
    pad = np.pad(L_, ((0, 0), (k, k)), mode='edge'); neigh = np.median(np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1, axis=1), axis=2)
    held = ((L_ - neigh)[:, f > 3000] > 15)
    best = 0; run = np.zeros(held.shape[1], int)
    for row in held: run = np.where(row, run + 1, 0); best = max(best, int(run.max()))
    return best / (SR / hop)

def measure(x):
    m = x.mean(1); n = 8192; w = np.hanning(n)
    S = (np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(m, n)[::4096] * w, axis=1)) ** 2).mean(0)
    f = np.fft.rfftfreq(n, 1 / SR); tot = S.sum() + 1e-20
    bands = {'sub': (0, 60), 'low': (60, 250), 'lowmid': (250, 800), 'mid': (800, 3000), 'high': (3000, 8000), 'air': (8000, SR / 2)}
    out = {f'band_{k}_db': round(float(10 * np.log10(S[(f >= a) & (f < b)].sum() / tot + 1e-12)), 2) for k, (a, b) in bands.items()}
    out['centroid_hz'] = round(float((S * f).sum() / tot), 1)
    rms = np.sqrt((m ** 2).mean()) + 1e-12; out['crest_db'] = round(float(20 * np.log10(np.abs(m).max() / rms + 1e-12)), 2)
    out['lufs'] = round(lufs(x), 2)
    M, Sd = (x[:, 0] + x[:, 1]) / 2, (x[:, 0] - x[:, 1]) / 2
    out['side_mid_db'] = round(float(10 * np.log10(((Sd ** 2).mean() + 1e-15) / ((M ** 2).mean() + 1e-15))), 2)
    out['steady_hf_s'] = round(steady_hf_s(m), 2)
    return out

def window_job(args):
    src, ver, s0, seg = args
    rng = np.random.default_rng(zlib.crc32(f'{src}|{ver}|{s0}'.encode()))
    variants = [([], seg)]
    for v in range(VARIANTS):
        ks = list(rng.choice(KINDS, size=int(rng.integers(1, 4)), replace=False)); y = seg; ps = []
        for kd in ks: y, p = treat(y, kd, rng); ps.append(p)
        if np.abs(y).max() > 1.0: y = y / np.abs(y).max() * 0.99
        variants.append((ps, y))
    return [(ps, measure(y), resample_poly(y.mean(1), 1, 2).astype(np.float32), len(y)) for ps, y in variants]

def gpu_free():
    return not os.path.exists(MARKER) and subprocess.run(['pgrep', '-x', 'uzdoom'], capture_output=True).returncode != 0

def main():
    from transformers import AutoModel, Wav2Vec2FeatureExtractor
    mdl = AutoModel.from_pretrained('m-a-p/MERT-v1-330M', trust_remote_code=True).to('cuda').half().eval()
    fe = Wav2Vec2FeatureExtractor.from_pretrained('m-a-p/MERT-v1-330M', trust_remote_code=True)
    from concurrent.futures import ProcessPoolExecutor
    X = []; jl = open(f'{OUT}/mix.jsonl', 'w'); t0 = time.time()
    with ProcessPoolExecutor(max_workers=10) as pool:
        for si, (group, src, ver, wav) in enumerate(SOURCES):
            if not os.path.exists(wav): print('missing', wav, flush=True); continue
            a = decode(wav); n = int(SEG * SR)
            jobs = [(src, ver, s0, a[s0:s0 + n]) for s0 in range(0, len(a), n) if len(a[s0:s0 + n]) >= 10 * SR]
            for (_, _, s0, _), res in zip(jobs, pool.map(window_job, jobs)):
                for vi, (ps, meas, mono24, ln) in enumerate(res):
                    while not gpu_free(): time.sleep(30)
                    with torch.no_grad():
                        xin = fe(mono24, sampling_rate=MSR, return_tensors='pt')['input_values'].to('cuda').half()
                        hs = mdl(xin, output_hidden_states=True).hidden_states
                        h = torch.stack([hs[i][0].float() for i in range(6, 19)]).mean(0)
                        segs = torch.stack([c.mean(0) for c in torch.tensor_split(h, K, dim=0)])
                    row = {'row': len(X), 'group': group, 'source': src, 'version': ver, 'window': round(s0 / SR, 1),
                           'seconds': round(ln / SR, 2), 'variant': vi, 'original': vi == 0, 'treatments': ps, **meas, 'wav': wav}
                    X.append(segs.cpu().numpy().astype(np.float16)); jl.write(json.dumps(row) + '\n')
            jl.flush(); print(f'[{si + 1}/{len(SOURCES)}] {group} {src} {ver}: {len(jobs)} windows, rows {len(X)}, {time.time() - t0:.0f} s', flush=True)
    jl.close(); np.save(f'{OUT}/X_mix.npy', np.stack(X)); print('DONE', np.stack(X).shape, flush=True)

if __name__ == '__main__':
    main()
