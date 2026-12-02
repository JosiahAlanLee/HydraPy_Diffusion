#!/usr/bin/env python3
"""Finish a seed-lab round whose renders completed but whose review was interrupted: re-run only Inkling's review
from the saved filmstrips and metrics, then record the round in the notebook and state, so seed_lab.py resumes at
the next round.        seed_lab_resume.py ROUND_NUMBER
"""
import base64, json, re, sys

import seed_lab as sl


def main():
    n = int(sys.argv[1])
    rd = sl.LAB / f"round-{n:03d}"
    state_f = sl.LAB / "state.json"
    state = json.loads(state_f.read_text()) if state_f.exists() else {"history": []}
    if any(r["round"] == n for r in state["history"]):
        raise SystemExit(f"round {n} is already recorded")
    exps = sl.parse_plan((rd / "plan.md").read_text())
    lib = {x["id"].lower(): x for x in sl.library()}
    for e in exps:  # what prepare() filled in for library sources
        if e["source"].lower() in lib:
            e["texture"] = lib[e["source"].lower()]["texture"]
    metrics = json.loads((rd / "metrics.json").read_text())
    errors = json.loads((rd / "errors.json").read_text())
    goals = (sl.LAB / "GOALS.md").read_text()
    desc = "\n".join(f"- {e['id']}: {e['hypothesis']} | source {e['source']}, {e['frames']} frames at stride {e['stride']}, "
                     f"flow {e['flow']}, skip {e['skip']} | metrics: "
                     f"{json.dumps(metrics.get(e['id'], 'failed: ' + str(errors.get(e['id']))[:300]))}" for e in exps)
    sheet = base64.b64encode((rd / "filmstrips.jpg").read_bytes()).decode()
    sl.al.log(f"seed round {n}: Inkling is watching (resumed)")
    review = sl.al.inkling([{"role": "system", "content": sl.SYSTEM}, {"role": "user", "content": [
        {"type": "text", "text": f"{goals}\n\nRound {n}. For each experiment, the top row is the source clip and the bottom "
         f"row the re-diffused result, 8 frames from start (left) to end (right). Judge what you SEE first; numbers only "
         f"explain it.\n{desc}\n\nMetric notes: change per frame is mean 8-bit change; follows_source_motion is how much "
         f"the result changes where the source changes (1 = only there); reinvention_vs_source: 0 = same image, "
         f"1 = unrelated.\n\n{sl.REVIEW_FORMAT}"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + sheet}}]}], max_tokens=8000)
    (rd / "review.md").write_text(review)
    fm = re.search(r"^Findings:\s*(.+?)(?=^Next:|\Z)", review, re.M | re.S)
    with open(sl.LAB / "NOTEBOOK.md", "a") as nb:
        nb.write(f"\n## Round {n}\n{fm.group(1).strip() if fm else review[:800]}\n")
    state["history"].append({"round": n, "experiments": [{k: e[k] for k in ("id", "source", "texture", "frames", "stride",
                             "fps", "prompt", "skip", "flow", "hypothesis")} for e in exps], "metrics": metrics,
                             "review": review})
    state_f.write_text(json.dumps(state, indent=1))
    sl.al.log(f"seed round {n} recorded")


if __name__ == "__main__":
    main()
