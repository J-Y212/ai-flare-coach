"""Coach a flare video: find each attempt, score it and say what to fix.

    python -m flare_pose.coach my_flares.mp4 --model runs/coach/coach.pt

Prints, per attempt: time range, rotations counted, the model's success
probability and mistake probabilities, and a tip for each detected mistake.
Measurements (rotations, hip height, knee angle, leg split) come straight
from the pose so you can see why.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .segment import TAGS, find_attempts

TIPS = {
    "short": "Fewer than 2 full circles. Build momentum from the entry swing and keep the "
             "legs circling; train with spotted or band-assisted flares to get the rhythm.",
    "hips_low": "Hips are dropping. Push tall through the support arm, lean the shoulders "
                "back over the hand, and lift the hips up toward shoulder height each circle.",
    "bent_legs": "Knees are bending. Lock the knees and point the toes; straight legs carry "
                 "more momentum and look cleaner.",
    "legs_closed": "Legs are too close together. Open into a wide V (straddle); a wider "
                   "split gives the legs room to pass the hands.",
}


def coach(raw, model_path=None, device="cpu"):
    from .process import keypoints_to_tensor

    attempts, _ = find_attempts(raw.kpts, raw.conf, raw.fps)
    net = None
    if model_path:
        import torch

        from .model import FlareCoachNet, features
        ck = torch.load(model_path, map_location=device)
        net = FlareCoachNet().to(device)
        net.load_state_dict(ck["state_dict"])
        net.eval()
    report = []
    for a in attempts:
        r = {"start_s": round(a.start_s, 2), "end_s": round(a.end_s, 2), "rotations": a.rotations,
             "hip_height": round(a.hip_height, 2), "knee_deg": round(a.knee_deg),
             "split": round(a.split, 2), "rule_success": a.success, "rule_tags": a.tags}
        tags = list(a.tags)
        if net is not None:
            import torch
            res = keypoints_to_tensor(raw.kpts[a.start:a.end], raw.conf[a.start:a.end], raw.fps)
            with torch.no_grad():
                x = torch.tensor(features(res["tensor"], res["conf"])[None], device=device)
                p = torch.sigmoid(net(x))[0].cpu().numpy()
            r["p_success"] = round(float(p[0]), 3)
            r["p_tags"] = {t: round(float(v), 3) for t, v in zip(TAGS, p[1:])}
            tags = [t for t, v in zip(TAGS, p[1:]) if v > 0.5]
        r["tips"] = [TIPS[t] for t in tags]
        report.append(r)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="a video, or a cached *.raw.npz")
    ap.add_argument("--model", default="runs/coach/coach.pt")
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    from .extract import RawPose, make_backend
    if args.video.endswith(".raw.npz"):
        raw = RawPose.load(args.video)
    else:
        from .stream import extract_video
        raw = extract_video(args.video, make_backend("rtmlib"), args.fps)
    model = args.model if Path(args.model).exists() else None
    if model is None:
        print(f"(no model at {args.model}; using the rule-based measurements only)")
    rep = coach(raw, model)
    if args.json:
        print(json.dumps(rep, indent=1))
        return
    if not rep:
        print("No flare attempt found. Film from the side or front with the whole body in frame.")
    for i, r in enumerate(rep, 1):
        verdict = r.get("p_success")
        verdict = f"success probability {verdict:.0%}" if verdict is not None else \
            ("success" if r["rule_success"] else "fail")
        print(f"\nAttempt {i}: {r['start_s']}-{r['end_s']}s  {verdict}")
        print(f"  circles {r['rotations']}, hip height {r['hip_height']} torso, "
              f"knee angle {r['knee_deg']} deg, leg split {r['split']} torso")
        for t in r["tips"]:
            print("  - " + t)
        if not r["tips"]:
            print("  - Clean attempt. Next: more circles, or link into airflares.")


if __name__ == "__main__":
    main()
