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
from .segment import (Attempt, LabelRules, SegmentRules, clean_track, count_cycles, find_attempts,
                      frame_features)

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


def _intervals(mask, start, fps, merge_s=0.3, min_s=0.15):
    """Active stretches in seconds; gaps shorter than merge_s are bridged and blips
    shorter than min_s dropped, so the report reads as a few clear time ranges."""
    from .segment import _runs
    runs = []
    for s, e in _runs(mask):
        if runs and s - runs[-1][1] <= merge_s * fps:
            runs[-1] = (runs[-1][0], e)
        else:
            runs.append((s, e))
    return [(round((start + s) / fps, 2), round((start + e) / fps, 2)) for s, e in runs
            if e - s >= min_s * fps]


# Looser posture test, used only when the strict one finds nothing: the app assumes the
# upload *is* a flare, so a borderline or messy attempt should still get coached.
RELAXED = SegmentRules(hand_floor=0.8, feet_up=0.0, leg_up=0.3, head_up=0.1, split=0.3,
                       min_len_s=0.4, min_cycles=0.0)


def _whole_clip_attempt(raw, lab: LabelRules = LabelRules()):
    """Treat every frame where the dancer is seen as one attempt (last resort)."""
    k = clean_track(raw.kpts, raw.conf)
    seen = np.where(np.isfinite(k[:, [11, 12], 1]).any(1))[0]
    if len(seen) < max(4, int(0.5 * raw.fps)):
        return None
    s, e = int(seen[0]), int(seen[-1]) + 1
    f = frame_features(k, raw.fps)
    med = lambda a: float(np.nanmedian(a[s:e])) if np.isfinite(a[s:e]).any() else float("nan")
    cyc = count_cycles(f["swing"][s:e], raw.fps)
    hip_h, knee, split = med(f["hip_h"]), med(f["knee"]), med(f["split"])
    tags = [t for t, bad in (("short", cyc < lab.min_rotations), ("hips_low", hip_h < lab.hip_height),
                             ("bent_legs", knee < lab.knee_deg), ("legs_closed", split < lab.split)) if bad]
    return Attempt(s, e, raw.fps, cyc, hip_h, knee, split, "short" not in tags and "hips_low" not in tags,
                   tags, core_start=s, core_end=e)


def find_attempts_for_upload(raw):
    """Attempts in an upload that is known to be a flare: strict rules, then relaxed
    rules, then the whole clip. Returns (attempts, how) with how in strict/relaxed/whole/none."""
    attempts, _ = find_attempts(raw.kpts, raw.conf, raw.fps)
    if attempts:
        return attempts, "strict"
    attempts, _ = find_attempts(raw.kpts, raw.conf, raw.fps, RELAXED)
    if attempts:
        return attempts, "relaxed"
    a = _whole_clip_attempt(raw)
    return ([a], "whole") if a is not None else ([], "none")


def coach(raw, model_path=None, device="cpu", assume_flare=True):
    """Returns (report list, FaultReports, per-frame probs list or None)."""
    from .segment import TAGS
    if assume_flare:
        attempts, how = find_attempts_for_upload(raw)
    else:
        attempts, _ = find_attempts(raw.kpts, raw.conf, raw.fps)
        how = "strict" if attempts else "none"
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
                    # Per-frame evidence alone blamed best in CV, both on the auto labels
                    # (52% vs 49% combined with the cause head, 43% cause head alone) and on
                    # the 38 eye-checked crashes (55% vs 42% / 39%), so the cause head is not
                    # used for the blame (it is still in the JSON report as cause_head).
                    sg = wg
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
        # A fault that was there the whole flare did not "start" at the beginning in any useful
        # sense: report it as chronic and point at the last second before the crash instead.
        chronic = False
        if fr.crash is not None and fr.cause_onset is not None and fr.crash - fr.cause_onset > 1.5 * raw.fps:
            chronic, fr.cause_onset = True, int(fr.crash - raw.fps)
        r = {"start_s": round(a.start_s, 2), "end_s": round(a.end_s, 2), "rotations": a.rotations,
             "hip_height": round(a.hip_height, 2), "knee_deg": round(a.knee_deg),
             "split": round(a.split, 2), "success": success,
             "p_success": None if clip is None else round(float(clip[0]), 3),
             "rule_tags": a.tags,
             "crash_s": None if fr.crash is None else round(fr.crash / raw.fps, 2),
             "crash_kind": fr.crash_kind or None,
             "cause": fr.cause, "cause_confidence": getattr(fr, "cause_conf", None),
             "cause_head": None if cpro is None else {g: round(float(v), 3) for g, v in zip(GROUPS, cpro)},
             "cause_text": FAULT_TEXT.get(fr.cause) if fr.cause else None,
             "cause_onset_s": None if fr.cause_onset is None else round(fr.cause_onset / raw.fps, 2),
             "cause_chronic": chronic,
             "detected_by": how, "faults": {}}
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


def _rank_faults(r):
    """Faults ordered by how much they matter: share of the attempt x crash weight."""
    from .faults import FaultRules
    cw = dict(zip(FAULTS, FaultRules().crash_weight))
    return sorted(r["faults"].items(), key=lambda kv: -kv[1]["fraction"] * cw.get(kv[0], 1.0))


def format_report(rep, top=3):
    """Short, ranked, human-readable coaching text for a list of attempt reports."""
    if not rep:
        return ("I couldn't see the dancer clearly enough to coach this clip. Film from the side "
                "or front, whole body in frame, camera still, good light.")
    ok = sum(r["success"] for r in rep)
    out = [f"{len(rep)} flare attempt{'s' if len(rep) > 1 else ''} found, {ok} landed."
           if len(rep) > 1 else ""]
    for i, r in enumerate(rep, 1):
        ps = r["p_success"]
        p = f" ({max(ps, 1 - ps):.0%} sure)" if ps is not None else ""
        circ = f"about {r['rotations']:g} circle{'s' if r['rotations'] != 1 else ''}"
        head = (f"Attempt {i} ({r['start_s']:.1f}-{r['end_s']:.1f}s): "
                f"{'LANDED' if r['success'] else 'DID NOT LAND'}{p}, {circ}.")
        if r.get("detected_by") in ("relaxed", "whole"):
            head += " (Hard to track; treat this as a rough read.)"
        out.append(head)
        ranked = _rank_faults(r)
        if r["crash_s"] is not None and r["cause"]:
            on, cr = r["cause_onset_s"], r["crash_s"]
            if r.get("cause_chronic"):
                when = f"a problem the whole flare, it gave out at {cr:.1f}s"
            elif on is not None and cr - on >= 0.1:
                when = f"going wrong from {on:.1f}s, down at {cr:.1f}s"
            else:
                when = f"at {cr:.1f}s"
            out.append(f"  What ended it: {r['cause_text'].lower()} ({when}).")
            out.append(f"  Main fix: {FAULT_TIPS[r['cause']]}")
            ranked = [kv for kv in ranked if kv[0] != r["cause"]]
        elif ranked:
            name, fd = ranked[0]
            out.append(f"  Main fix: {fd['text'].lower()} for {fd['fraction']:.0%} of the flare. {fd['tip']}")
            ranked = ranked[1:]
        else:
            out.append("  Clean. Next: more circles, or link into airflares.")
        extra = []
        if "short" in r["rule_tags"]:
            extra.append(TIPS["short"])
        for name, fd in ranked[:max(0, top - len(extra))]:
            when = ", ".join(f"{a:.1f}-{b:.1f}s" for a, b in fd["when_s"][:2])
            extra.append(f"{fd['text']} ({when}{', ...' if len(fd['when_s']) > 2 else ''}). {fd['tip']}")
        if extra:
            out.append("  Also work on:")
            out += [f"   {k}. {t}" for k, t in enumerate(extra, 1)]
    return "\n".join(x for x in out if x)


def _ffmpeg():
    """An ffmpeg binary: system one, else the one bundled with imageio-ffmpeg, else None."""
    import shutil
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _readable(video_path):
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    return ok


def _to_h264(src, dst, scale=None):
    """Re-encode to H.264 mp4 (plays in every browser; OpenCV reads it). True on success."""
    import subprocess
    exe = _ffmpeg()
    if exe is None:
        return False
    vf = ["-vf", scale] if scale else []
    cmd = [exe, "-y", "-loglevel", "error", "-nostdin", "-i", str(src), "-an", *vf, "-c:v", "libx264",
           "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)]
    return subprocess.run(cmd).returncode == 0 and Path(dst).exists()


def run_coach(video_path, model_path="runs/coach/coach.pt", render_path=None, fps=15,
              mode="lightweight", device="cpu", max_labels=2, whole=False, backend=None):
    """Upload -> (per-attempt report list, coaching text). Writes the annotated video to
    render_path when given. Assumes the clip is a flare (falls back to looser detection)."""
    from .extract import RawPose, make_backend
    step = 1
    if str(video_path).endswith(".raw.npz"):
        raw = RawPose.load(video_path)
    else:
        from .stream import extract_video, sample_step, video_info
        if not _readable(video_path):
            # e.g. HEVC .mov from a phone that this OpenCV build cannot decode
            import tempfile
            conv = Path(tempfile.mkdtemp()) / "input.mp4"
            if not _to_h264(video_path, conv, "scale='min(960,iw)':-2"):
                raise ValueError(f"cannot read video {video_path} (and no ffmpeg to convert it)")
            video_path = conv
        step = sample_step(video_info(video_path)[0], fps)
        raw = extract_video(video_path, backend or make_backend("rtmlib", mode=mode, device=device),
                            fps, progress=False)
    model = model_path if model_path and Path(model_path).exists() else None
    import warnings
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN frames where nobody is seen
        rep, freps, probs = coach(raw, model, device)
    text = format_report(rep)
    if model is None:
        text = f"(no model at {model_path}; using pose measurements only)\n" + text
    if render_path and rep and not str(video_path).endswith(".raw.npz"):
        from .render import render
        verdicts = [f"Attempt {i}: {'LANDED' if r['success'] else 'DID NOT LAND'}" for i, r in enumerate(rep, 1)]
        tmp = Path(str(render_path) + ".mp4v.mp4")
        render(str(video_path), raw, freps, verdicts, str(tmp), step=step, probs=probs,
               only_attempts=not whole, max_labels=max_labels)
        # OpenCV writes MPEG-4 Part 2, which browsers will not play: re-encode to H.264
        if _to_h264(tmp, render_path):
            tmp.unlink()
        else:
            tmp.replace(render_path)
    return rep, text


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
    if args.render and args.video.endswith(".raw.npz"):
        raise SystemExit("--render needs the video file, not a .raw.npz")
    rep, text = run_coach(args.video, args.model, args.render, args.fps, args.mode,
                          max_labels=args.max_labels, whole=args.whole)
    print(json.dumps(rep, indent=1) if args.json else text)
    if args.render and rep:
        print(f"\nannotated video: {args.render}")

if __name__ == "__main__":
    main()
