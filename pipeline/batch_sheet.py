#!/usr/bin/env python3
"""Build a review batch from the art lab: every texture made since the last batch, most interesting first.

    batch_sheet.py            -> loop/batches/batch-NN.jpg + batch-NN.md, prints both paths
Remembers what it already sent in loop/batches/sent.json.
"""
import json, re
from pathlib import Path

from PIL import Image, ImageDraw

LOOP = Path(__file__).resolve().parent / "loop"
OUT = LOOP / "batches"


def interest(review):
    m = re.search(r"^\**Interest:?\**:?\s*(.+)$", review, re.M | re.I)
    return {k: int(v) for k, v in re.findall(r"\b(fb|[a-z])\s*=\s*(\d+)", m.group(1))} if m else {}


def main():
    OUT.mkdir(exist_ok=True)
    sent_f = OUT / "sent.json"
    sent = json.loads(sent_f.read_text()) if sent_f.exists() else {"rounds": [], "n": 0}
    state = json.loads((LOOP / "state.json").read_text())
    new = [r for r in state["history"] if r["round"] not in sent["rounds"] and r.get("experiments")]
    if not new:
        print("nothing new")
        return
    items, notes = [], []
    for r in new:
        rd = LOOP / f"round-{r['round']:03d}"
        sc = interest(r.get("review", ""))
        for e in r["experiments"]:
            p = rd / f"{e['id']}.png"
            if p.exists():
                items.append((sc.get(e["id"], 0), f"R{r['round']}{e['id']}  {sc.get(e['id'], '?')}/10", p))
        em = re.search(r"^\**Emergent findings:?\**:?\s*(.+?)(?=^\**Lineage|\Z)", r.get("review", ""), re.M | re.S | re.I)
        notes.append(f"Round {r['round']}: " + (em.group(1).strip() if em else "(no findings line)"))
    items.sort(key=lambda t: -t[0])
    cols, tile = 4, 256
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * (tile + 18)), (20, 20, 20))
    d = ImageDraw.Draw(sheet)
    for k, (_, label, p) in enumerate(items):
        x, y = (k % cols) * tile, (k // cols) * (tile + 18)
        sheet.paste(Image.open(p).convert("RGB").resize((tile, tile), Image.LANCZOS), (x, y + 18))
        d.text((x + 4, y + 3), label, fill=(235, 235, 235))
    sent["n"] += 1
    jpg, md = OUT / f"batch-{sent['n']:02d}.jpg", OUT / f"batch-{sent['n']:02d}.md"
    sheet.save(jpg, quality=88)
    lin = state.get("lineage")
    md.write_text(f"# Batch {sent['n']}: rounds {new[0]['round']}-{new[-1]['round']}\n\n"
                  "Labels: R<round><experiment> and Inkling's interest score; fb = feedback generation.\n\n"
                  + "\n\n".join(notes)
                  + (f"\n\nLineage: generation {lin['generation']} from {lin['origin_label']}." if lin else ""))
    full = OUT / f"batch-{sent['n']:02d}"  # full 512 px originals, best first, for review and upscaling
    full.mkdir(exist_ok=True)
    for k, (score, label, p) in enumerate(items):
        (full / f"{k + 1:02d}_{label.split()[0]}_{score}of10.png").write_bytes(p.read_bytes())
    sent["rounds"] += [r["round"] for r in new]
    sent_f.write_text(json.dumps(sent))
    print(jpg)
    print(md)
    print(full)


if __name__ == "__main__":
    main()
