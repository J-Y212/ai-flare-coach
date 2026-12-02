"""Coach a flare video: find each attempt, say whether it worked, pinpoint where
and when it went wrong, and render an annotated video.

    python -m flare_pose.coach my_flares.mp4 --model runs/coach/coach.pt --render coached.mp4

Per attempt it prints: time range, circles counted, success probability, the
crash time and the body part blamed for it (e.g. "hips dropping too low,
starting at 3.1 s, crash at 3.6 s"), every body-part fault with when it was
active, and a tip for each. The rendered video circles and labels the body
part at fault on every frame where it is wrong and freezes on the crash.

Per-frame faults come from the model's per-frame head when a model is given
(probability > 0.5), otherwise from the pose measurements (faults.py). The
crash frame itself is always measured from the pose (first floor contact, or
the end of the flare posture).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .faults import (FAULT_GROUP, FAULT_TEXT, FAULT_TIPS, FAULTS, GROUPS, analyse_attempt,
                     per_frame)
from .segment import clean_track, find_attempts

TIPS = {
    "short": "Fewer than 2 full circles. Build momentum from the entry swing and keep the legs "
             "circling; spotted or band-assisted flares help with the rhythm.",
}


def _load_model(path, device):
    import torch

    from .model import FlareCoachNet
    ck = torch.load(path, map_location=device)
    net = FlareCoachNet().to(device)
    missing, _ = net.load_state_dict(ck["state_dict"], strict=False)
    net.has_cause_head = not any(k.startswith("cause_") for k in missing)
    net.eval()
    return net


def _frame_probs(net, raw, a, device):
    """Model probabilities: clip (1+tags,) and per-frame (L, FAULTS) at the track rate."""
    import torch

    from .model import features
    from .process import keypoints_to_tensor
    res = keypoints_to_tensor(raw.kpts[a.start:a.end], raw.conf[a.start:a.end], raw.fps)
    with torch.no_grad():
        x = torch.tensor(features(res["tensor"], res["conf"])[None], device=device)
        clip, frame, cause = net.forward_all(x, return_cause=True)
    cause = torch.softmax(cause, -1)[0].cpu().numpy() if getattr(net, "has_cause_head", False) else None
    clip = torch.sigmoid(clip)[0].cpu().numpy()
    frame = torch.sigmoid(frame)[0].cpu().numpy()  # (64, F)
    L = a.end - a.start
    src = np.linspace(0, len(frame) - 1, L)
    per = np.stack([np.interp(src, np.arange(len(frame)), frame[:, j]) for j in range(frame.shape[1])], 1)
    return clip, per, cause


def _intervals(mask, start, fps):
    from .segment import _runs
    return [(round((start + s) / fps, 2), round((start + e) / fps, 2)) for s, e in _runs(mask)]


def coach(raw, model_path=None, device="cpu"):
    """Returns (report list, FaultReports, per-frame probs list or None)."""
    from .segment import TAGS
    attempts, _ = find_attempts(raw.kpts, raw.conf, raw.fps)
    net = _load_model(model_path, device) if model_path else None
    cache = per_frame(clean_track(raw.kpts, raw.conf), raw.fps) if attempts else None
    report, freps, probs = [], [], []
    for a in attempts:
        clip = per = cpro = None
        success = a.success
        if net is not None:
            clip, per, cpro = _frame_probs(net, raw, a, device)
            success = bool(clip[0] > 0.5)
        fr = analyse_attempt(raw.kpts, raw.conf, raw.fps, a.start, a.end, success, cache=cache,
                             core=(a.core_start, a.core_end))
        if per is not None:
            fr.active = per > 0.5
            if fr.crash is not None:
                # blame from the model: most probable fault just before the crash
                lb = max(0, fr.crash - fr.start - int(0.6 * raw.fps))
                win = per[lb:fr.crash - fr.start + 1]
                if len(win):
                    # blame = cause head (body-part group) x per-frame evidence just before
                    # the crash; the side within the group comes from the per-frame evidence
                    w = win.mean(0) / max(1e-9, win.mean(0).sum())
                    wg = np.zeros(len(GROUPS))
                    for jj, g in enumerate(FAULT_GROUP):
                        wg[g] = max(wg[g], w[jj])
                    sg = wg * cpro if cpro is not None else wg
                    g = int(np.argmax(sg))
                    members = [jj for jj, gg in enumerate(FAULT_GROUP) if gg == g]
                    j = max(members, key=lambda jj: w[jj])
                    fr.cause_conf = float(sg[g] / max(1e-9, sg.sum()))
                    fr.cause = FAULTS[j]
                    t = fr.crash - fr.start
                    tw = np.where(per[lb:fr.crash - fr.start + 1, j] > 0.5)[0]
                    t = lb + int(tw[-1]) if len(tw) else fr.crash - fr.start
                    while t > 0 and per[t - 1, j] > 0.5:
                        t -= 1
                    fr.cause_onset = fr.start + t
        r = {"start_s": round(a.start_s, 2), "end_s": round(a.end_s, 2), "rotations": a.rotations,
             "hip_height": round(a.hip_height, 2), "knee_deg": round(a.knee_deg),
             "split": round(a.split, 2), "success": success,
             "p_success": None if clip is None else round(float(clip[0]), 3),
             "rule_tags": a.tags,
             "crash_s": None if fr.crash is None else round(fr.crash / raw.fps, 2),
             "crash_kind": fr.crash_kind or None,
             "cause": fr.cause, "cause_confidence": getattr(fr, "cause_conf", None),
             "cause_text": FAULT_TEXT.get(fr.cause) if fr.cause else None,
             "cause_onset_s": None if fr.cause_onset is None else round(fr.cause_onset / raw.fps, 2),
             "faults": {}}
        for j, name in enumerate(FAULTS):
            iv = _intervals(fr.active[:, j], fr.start, raw.fps)
            if iv:
                r["faults"][name] = {"text": FAULT_TEXT[name], "when_s": iv,
                                     "fraction": round(float(fr.active[:, j].mean()), 2),
                                     "tip": FAULT_TIPS[name]}
        if clip is not None:
            r["p_tags"] = {t: round(float(v), 3) for t, v in zip(TAGS, clip[1:])}
        report.append(r)
        freps.append(fr)
        probs.append(per)
    return report, freps, (probs if net is not None else None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="a video, or a cached *.raw.npz (no --render then)")
    ap.add_argument("--model", default="runs/coach/coach.pt")
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--mode", default="lightweight", help="rtmlib pose model size")
    ap.add_argument("--render", help="write an annotated video here, e.g. coached.mp4")
    ap.add_argument("--whole", action="store_true", help="render the whole video, not only attempts")
    ap.add_argument("--max-labels", type=int, default=2, help="faults drawn per frame (worst first)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    from .extract import RawPose, make_backend
    step = 1
    if args.video.endswith(".raw.npz"):
        raw = RawPose.load(args.video)
    else:
        from .stream import extract_video, sample_step, video_info
        step = sample_step(video_info(args.video)[0], args.fps)
        raw = extract_video(args.video, make_backend("rtmlib", mode=args.mode), args.fps)
    model = args.model if Path(args.model).exists() else None
    if model is None:
        print(f"(no model at {args.model}; using pose measurements only)")
    rep, freps, probs = coach(raw, model)

    if args.json:
        print(json.dumps(rep, indent=1))
    elif not rep:
        print("No flare attempt found. Film from the side or front with the whole body in frame.")
    for i, r in enumerate(rep if not args.json else [], 1):
        p = f" (success probability {r['p_success']:.0%})" if r["p_success"] is not None else ""
        print(f"\nAttempt {i}: {r['start_s']}-{r['end_s']}s  {'SUCCESS' if r['success'] else 'FAIL'}{p}")
        print(f"  circles {r['rotations']}, hip height {r['hip_height']} torso, "
              f"knee angle {r['knee_deg']} deg, leg split {r['split']} torso")
        if r["crash_s"] is not None:
            print(f"  >> Crash at {r['crash_s']}s ({r['crash_kind'].replace('_', ' ')}). "
                  f"Cause: {r['cause_text']}, starting at {r['cause_onset_s']}s.")
            print(f"     Fix: {FAULT_TIPS[r['cause']]}")
        if "short" in r["rule_tags"]:
            print("  - " + TIPS["short"])
        for name, fd in r["faults"].items():
            if name == r["cause"]:
                continue
            when = ", ".join(f"{a}-{b}s" for a, b in fd["when_s"][:4])
            print(f"  - {fd['text']} ({when}). {fd['tip']}")
        if r["success"] and not r["faults"]:
            print("  - Clean attempt. Next: more circles, or link into airflares.")

    if args.render:
        if args.video.endswith(".raw.npz"):
            raise SystemExit("--render needs the video file, not a .raw.npz")
        from .render import render
        verdicts = [f"Attempt {i}: {'SUCCESS' if r['success'] else 'FAIL'}" for i, r in enumerate(rep, 1)]
        render(args.video, raw, freps, verdicts, args.render, step=step, probs=probs,
               only_attempts=not args.whole, max_labels=args.max_labels)
        print(f"\nannotated video: {args.render}")


if __name__ == "__main__":
    main()
