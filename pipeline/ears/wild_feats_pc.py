#!/usr/bin/env python3
# Claude 12-03: "in the wild" set for Inkling's ears: Josiah's raw live recordings (Mac Studio archive, Ableton Live Recordings;
# Josiah: "If we need examples of badly mastered audio, I have made tons of it"). No synthetic variants: each consecutive 30 s window
# (partial >= 10 s kept, near-silent windows skipped) gets the same MERT features and measurements as mix_feats.py, plus peak_dbfs,
# clip_frac (samples at |x| >= 0.999) and dc_offset. Audio never leaves the PC.
# usage: python -P wild_feats.py OUTDIR
import os, sys, json, time, glob, subprocess
import numpy as np, torch
from scipy.signal import resample_poly
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
sys.argv = [sys.argv[0], OUT]
sys.path.append(os.path.dirname(os.path.abspath(__file__)))   # appended, not first: this folder has a profile.py that would shadow the stdlib
import mix_feats_pc as M   # snapshot name; on the PC the file is audio-taste/mix_feats.py
ROOT = '/media/echevarian/Expansion/Mac-Studio-archive-2026-10-27/Music/Ableton/Live Recordings'
FILES = sorted(f for f in glob.glob(f'{ROOT}/**/*', recursive=True) if f.lower().endswith(('.wav', '.aif', '.aiff', '.flac', '.mp3')))

def channels(p):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=channels', '-of', 'csv=p=0', p], capture_output=True, text=True).stdout.split()
    return int(r[0]) if r else 2

def win_job(args):
    seg = args
    meas = M.measure(seg); m = seg.mean(1)
    meas['peak_dbfs'] = round(float(20 * np.log10(np.abs(seg).max() + 1e-12)), 2)
    meas['clip_frac'] = round(float((np.abs(seg) >= 0.999).mean()), 6)
    meas['dc_offset'] = round(float(m.mean()), 6)
    return meas, resample_poly(m, 1, 2).astype(np.float32), len(seg)

def main():
    from transformers import AutoModel, Wav2Vec2FeatureExtractor
    from concurrent.futures import ProcessPoolExecutor
    mdl = AutoModel.from_pretrained('m-a-p/MERT-v1-330M', trust_remote_code=True).to('cuda').half().eval()
    fe = Wav2Vec2FeatureExtractor.from_pretrained('m-a-p/MERT-v1-330M', trust_remote_code=True)
    X = []; jl = open(f'{OUT}/wild.jsonl', 'w'); t0 = time.time(); skipped = 0
    with ProcessPoolExecutor(max_workers=10) as pool:
        for fi, f in enumerate(FILES):
            a = M.decode(f); n = int(M.SEG * M.SR); ch = channels(f)
            starts = [s for s in range(0, len(a), n) if len(a[s:s + n]) >= 10 * M.SR]
            for s, (meas, mono24, ln) in zip(starts, pool.map(win_job, [a[s:s + n] for s in starts])):
                if meas['lufs'] < -50: skipped += 1; continue
                while not M.gpu_free(): time.sleep(30)
                with torch.no_grad():
                    xin = fe(mono24, sampling_rate=M.MSR, return_tensors='pt')['input_values'].to('cuda').half()
                    hs = mdl(xin, output_hidden_states=True).hidden_states
                    h = torch.stack([hs[i][0].float() for i in range(6, 19)]).mean(0)
                    segs = torch.stack([c.mean(0) for c in torch.tensor_split(h, M.K, dim=0)])
                row = {'row': len(X), 'group': 'josiah_live_raw', 'source': os.path.relpath(f, ROOT), 'channels': ch,
                       'window': round(s / M.SR, 1), 'seconds': round(ln / M.SR, 2), **meas}
                if ch == 1: row['side_mid_db'] = None   # mono recording: width is meaningless
                X.append(segs.cpu().numpy().astype(np.float16)); jl.write(json.dumps(row) + '\n')
            jl.flush(); print(f'[{fi + 1}/{len(FILES)}] {os.path.basename(f)}: rows {len(X)}, skipped silent {skipped}, {time.time() - t0:.0f} s', flush=True)
    jl.close(); np.save(f'{OUT}/X_wild.npy', np.stack(X)); print('DONE', np.stack(X).shape, 'skipped', skipped, flush=True)

if __name__ == '__main__':
    main()
