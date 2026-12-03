#!/usr/bin/env python3
# Claude 12-03: MERT features for Inkling's own Leviathan renders (Mac request: "have Inkling listen to its own Rust Gantry render next").
# Same recipe as caption_feats.py: MERT-v1-330M fp16, 24 kHz mono, time-mean... per clip: hidden layers 6..18 averaged, frames
# average-pooled into K=8 contiguous segments -> [8, 1024]. Windows per track: the middle 30 s (as in training) plus consecutive
# 30 s windows from 0 s (hop 30 s; a last partial window is kept only if >= 10 s).
# usage: python -P listen_feats.py OUTDIR   (track list below)
import os, sys, json, subprocess, time
import numpy as np, torch
os.environ.setdefault('HF_HUB_OFFLINE', '1')
from transformers import AutoModel, Wav2Vec2FeatureExtractor
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
SR, K, SEG = 24000, 8, 30.0
MARKER = os.path.expanduser('~/dev/shared/PLAYTEST-IN-PROGRESS')
L = os.path.expanduser('~/dev/shared/claude/engine/inkling-loop')
TRACKS = [('rust_gantry', 'r1', f'{L}/inkling-gantry/wav/inkrust_gantry.wav'),
          ('rust_gantry', 'r2b', f'{L}/inkling-gantry-r2b/wav/inkrust_gantry.wav'),
          ('iron_weir', 'r1', f'{L}/inkling-pair2/wav/inkiron_weir.wav'),
          ('salt_furnace', 'r1', f'{L}/inkling-pair2/wav/inksalt_furnace.wav')]
for v, d in (('r1', 'inkling-r1'), ('r2', 'inkling-r2'), ('r3_as_delivered', 'inkling-r3-asdelivered'), ('r3_on_r2', 'inkling-r3-on-r2')):
    TRACKS += [('cold_relay', v, f'{L}/{d}/wav/inkcold_relay.wav'), ('ash_signal', v, f'{L}/{d}/wav/inkash_signal.wav')]
def gpu_free():
    return not os.path.exists(MARKER) and subprocess.run(['pgrep', '-x', 'uzdoom'], capture_output=True).returncode != 0
def decode(p):
    b = subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True).stdout
    return np.frombuffer(b, np.float32).copy()
def main():
    m = AutoModel.from_pretrained('m-a-p/MERT-v1-330M', trust_remote_code=True).to('cuda').half().eval()
    fe = Wav2Vec2FeatureExtractor.from_pretrained('m-a-p/MERT-v1-330M', trust_remote_code=True)
    X, rows = [], []
    for track, version, wav in TRACKS:
        if not os.path.exists(wav): print('missing', wav, flush=True); continue
        a = decode(wav); dur = len(a) / SR; n = int(SEG * SR)
        wins = []
        mid = max(0, (len(a) - n) // 2); wins.append(('mid', a[mid:mid + n]))
        for s in range(0, len(a), n):
            seg = a[s:s + n]
            if len(seg) >= 10 * SR: wins.append((round(s / SR, 1), seg))
        for w, seg in wins:
            while not gpu_free(): time.sleep(30)
            with torch.no_grad():
                x = fe(seg, sampling_rate=SR, return_tensors='pt')['input_values'].to('cuda').half()
                hs = m(x, output_hidden_states=True).hidden_states
                h = torch.stack([hs[i][0].float() for i in range(6, 19)]).mean(0)
                segs = torch.stack([c.mean(0) for c in torch.tensor_split(h, K, dim=0)])
            rows.append({'row': len(X), 'track': track, 'version': version, 'window': w, 'seconds': round(len(seg) / SR, 2),
                         'duration': round(dur, 2), 'wav': wav})
            X.append(segs.cpu().numpy().astype(np.float16))
        print(f'{track} {version}: {len(wins)} windows ({dur:.0f} s)', flush=True)
    np.save(f'{OUT}/X_renders.npy', np.stack(X))
    with open(f'{OUT}/renders.jsonl', 'w') as f:
        for r in rows: f.write(json.dumps(r) + '\n')
    print('DONE', np.stack(X).shape, flush=True)
if __name__ == '__main__':
    main()
