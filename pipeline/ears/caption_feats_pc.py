#!/usr/bin/env python3
# Claude 12-02: MERT features for music-caption pairs, for the Inkling "ear drums" ridge (MERT -> Inkling 2 Mini L5).
# Per clip: one MERT-v1-330M pass over up to SEG_S seconds (the middle of the clip), the time-mean of hidden layers 6..18,
# frames average-pooled into K=8 contiguous time segments -> X [N, 8, 1024] fp16. Captions -> captions.jsonl (one line per caption,
# 'row' = index into X; several captions may share a row).
# usage: caption_feats.py sdd|mtt OUTDIR   (inputs under ~/dev/shared/inputs/audio-captions-20261202)
import os, sys, json, subprocess, csv, glob, time
import numpy as np, torch
os.environ.setdefault('HF_HUB_OFFLINE', '1')
from transformers import AutoModel, Wav2Vec2FeatureExtractor

SRC, OUT = sys.argv[1], sys.argv[2]
IN = os.path.expanduser('~/dev/shared/inputs/audio-captions-20261202')
SR, K, SEG_S = 24000, 8, 30.0
MARKER = os.path.expanduser('~/dev/shared/PLAYTEST-IN-PROGRESS')
os.makedirs(OUT, exist_ok=True)

def gpu_free():
    return not os.path.exists(MARKER) and subprocess.run(['pgrep', '-x', 'uzdoom'], capture_output=True).returncode != 0

def duration(p):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', p], capture_output=True, text=True)
    try: return float(r.stdout.strip())
    except ValueError: return 0.0

def decode_mid(p):
    d = duration(p); ss = max(0.0, (d - SEG_S) / 2) if d > SEG_S else 0.0
    b = subprocess.run(['ffmpeg', '-v', 'error', '-ss', '%.2f' % ss, '-t', '%.2f' % SEG_S, '-i', p, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True).stdout
    return np.frombuffer(b, np.float32).copy()

def items():
    """yield (clip_key, audio_path, [(caption_id, text, split)])"""
    if SRC == 'sdd':
        rows = list(csv.DictReader(open(f'{IN}/sdd/song_describer.csv', newline='')))
        by = {}
        for r in rows:
            by.setdefault(r['path'], []).append(r)
        for path, rs in sorted(by.items()):
            ap = os.path.join(IN, 'sdd', 'audio', path)
            if not os.path.exists(ap):
                stem = os.path.splitext(os.path.basename(path))[0]   # the zip names them <track_id>.2min.mp3
                cand = glob.glob(os.path.join(IN, 'sdd', 'audio', '**', stem + '.mp3'), recursive=True) + glob.glob(os.path.join(IN, 'sdd', 'audio', '**', stem + '.2min.mp3'), recursive=True)
                ap = cand[0] if cand else ap
            # Song Describer is the held-out test set for the ear drums
            yield path, ap, [(r['caption_id'], r['caption'], 'test') for r in rs]
    elif SRC == 'mtt':
        # 12-03: no pandas/pyarrow in this env; lpmc_mtt.jsonl = the three parquets flattened, 'split' taken from the file name
        rows = [json.loads(l) for l in open(f'{IN}/lpmc/lpmc_mtt.jsonl')]
        capcols = [c for c in rows[0] if c.startswith('caption_')]
        for r in rows:
            ap = os.path.join(IN, 'mtt', 'mp3', r['path'])
            split = 'valid' if str(r.get('split', 'train')) in ('valid', 'test') else 'train'   # Mac pipeline split names: train / valid (MTT) / test (SDD)
            caps = [(f"{r['track_id']}:{c}", str(r[c]), split) for c in capcols if isinstance(r[c], str) and r[c].strip()]
            if caps: yield str(r['track_id']), ap, caps

def main():
    dev = 'cuda'
    m = AutoModel.from_pretrained('m-a-p/MERT-v1-330M', trust_remote_code=True).to(dev).half().eval()
    fe = Wav2Vec2FeatureExtractor.from_pretrained('m-a-p/MERT-v1-330M', trust_remote_code=True)
    X, out, n, t0, miss = [], open(f'{OUT}/captions_{SRC}.jsonl', 'w'), 0, time.time(), 0
    for key, ap, caps in items():
        if not os.path.exists(ap): miss += 1; continue
        a = decode_mid(ap)
        if a.size < SR * 2: miss += 1; continue
        while not gpu_free(): time.sleep(30)
        with torch.no_grad():
            x = fe(a, sampling_rate=SR, return_tensors='pt')['input_values'].to(dev).half()
            hs = m(x, output_hidden_states=True).hidden_states
            h = torch.stack([hs[i][0].float() for i in range(6, 19)]).mean(0)  # T x 1024
            segs = torch.stack([c.mean(0) for c in torch.tensor_split(h, K, dim=0)])  # K x 1024
        row = len(X); X.append(segs.cpu().numpy().astype(np.float16))
        for cid, text, split in caps:
            out.write(json.dumps({'id': cid, 'clip': key, 'source': SRC, 'split': split, 'text': text, 'row': row}) + '\n')
        n += 1
        if n % 500 == 0: print(f'{n} clips {n / (time.time() - t0):.1f}/s missing {miss}', flush=True)
    out.close(); np.save(f'{OUT}/X_{SRC}.npy', np.stack(X))
    print(f'DONE {SRC}: {n} clips, missing {miss}, X {np.stack(X).shape}', flush=True)

if __name__ == '__main__':
    main()
