"""Draw the coach's findings onto the video.

For each frame inside an attempt: the skeleton (green, joints at fault in red),
a circle around every body part that is at fault with its label next to it, a
banner with the attempt verdict, and a timeline strip at the bottom showing
where each fault was active and where the crash happened. At the crash frame
the video freezes for `freeze_s` seconds with the cause circled and spelled out.
"""
from __future__ import annotations

import numpy as np

from .faults import FAULT_TEXT, FAULTS
from .skeleton import SKELETON_EDGES

RED, GREEN, YELLOW, WHITE, BLACK = (40, 40, 230), (80, 200, 80), (0, 220, 255), (255, 255, 255), (0, 0, 0)
FAULT_COLORS = {f: c for f, c in zip(FAULTS, [(40, 40, 230), (0, 140, 255), (255, 120, 0),
                                              (200, 0, 200), (255, 0, 160), (0, 200, 200),
                                              (120, 120, 255)])}


def _text(img, s, org, scale, color, thick=2):
    import cv2
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_frame(img, kp, conf, faults_here, rep, t, verdict, crash_text=None, thr=0.3, big=False):
    """faults_here: list of fault names active at sampled frame t."""
    import cv2
    H, W = img.shape[:2]
    lw = max(2, W // 320)
    bad = {j for f in faults_here for j in rep.joints(t, f)}
    for a, b in SKELETON_EDGES:
        if conf[a] > thr and conf[b] > thr and np.isfinite(kp[[a, b]]).all():
            c = RED if (a in bad and b in bad) else GREEN
            cv2.line(img, tuple(kp[a].astype(int)), tuple(kp[b].astype(int)), c, lw, cv2.LINE_AA)
    torso = np.linalg.norm(np.nanmean(kp[[5, 6]], 0) - np.nanmean(kp[[11, 12]], 0))
    r0 = int(max(14, 0.35 * torso if np.isfinite(torso) else 20))
    used = []
    for f in faults_here:
        js = [j for j in rep.joints(t, f) if conf[j] > thr and np.isfinite(kp[j]).all()]
        if not js:
            continue
        p = kp[js].mean(0)
        r = int(r0 + (np.ptp(kp[js], axis=0).max() / 2 if len(js) > 1 else 0))
        r = int(r * (1.6 if big else 1.0))
        col = FAULT_COLORS[f]
        cv2.circle(img, tuple(p.astype(int)), r, col, lw + (2 if big else 0), cv2.LINE_AA)
        # label, nudged so labels don't stack on top of each other
        y = int(p[1] - r - 8)
        while any(abs(y - u) < 22 for u in used):
            y -= 22
        used.append(y)
        _text(img, FAULT_TEXT[f], (int(max(5, min(W - 300, p[0] - 60))), max(20, y)),
              0.6 if not big else 0.8, col)
    _text(img, verdict, (10, 30), 0.8, GREEN if verdict.endswith("SUCCESS") else YELLOW)
    if crash_text:
        _text(img, crash_text, (10, 62), 0.75, RED)
    return img


def draw_timeline(img, rep, t, src_t_frac):
    """Fault timeline for the attempt along the bottom; cursor at the current time."""
    import cv2
    H, W = img.shape[:2]
    n = len(FAULTS)
    row = 6
    y0 = H - row * n - 6
    cv2.rectangle(img, (0, y0 - 4), (W, H), (30, 30, 30), -1)
    L = rep.active.shape[0]
    for j, f in enumerate(FAULTS):
        on = rep.active[:, j]
        for s in np.where(on)[0]:
            x0, x1 = int(s / L * W), int((s + 1) / L * W) + 1
            cv2.rectangle(img, (x0, y0 + j * row), (x1, y0 + (j + 1) * row - 1), FAULT_COLORS[f], -1)
    if rep.crash is not None:
        xc = int((rep.crash - rep.start) / L * W)
        cv2.line(img, (xc, y0 - 4), (xc, H), RED, 3)
    xt = int(src_t_frac * W)
    cv2.line(img, (xt, y0 - 4), (xt, H), WHITE, 2)
    return img


def render(video, raw, reports, verdicts, out_path, step=1, freeze_s=1.2, only_attempts=True,
           probs=None, max_side=960, max_labels=2):
    """Write an annotated mp4.

    raw:      RawPose at the sampled rate (keypoints in raw.frame_hw pixels).
    reports:  FaultReport per attempt (sampled-frame indices).
    verdicts: text per attempt, e.g. "Attempt 1: FAIL".
    step:     source frames per sampled frame.
    probs:    optional per-attempt (L, len(FAULTS)) per-frame model probabilities; when given,
              a fault is drawn where prob > 0.5 instead of the rule.
    """
    import cv2
    from .faults import FAULT_TEXT as FT
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    writer = None
    ranges = [(r.start * step, r.end * step) for r in reports]
    if only_attempts:
        want = sorted(ranges)
    else:
        want = [(0, n_src)]
    for a0, a1 in want:
        cap.set(cv2.CAP_PROP_POS_FRAMES, a0)
        for i in range(a0, a1):
            ok, img = cap.read()
            if not ok:
                break
            h0, w0 = img.shape[:2]
            s = min(1.0, max_side / max(h0, w0))
            if s < 1:
                img = cv2.resize(img, (int(w0 * s), int(h0 * s)))
            if writer is None:
                H, W = img.shape[:2]
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
            t = min(i // step, len(raw.kpts) - 1)
            ks = img.shape[1] / raw.frame_hw[1] if raw.frame_hw[1] else 1.0
            kp, cf = raw.kpts[t] * ks, raw.conf[t]
            ai = next((n for n, r in enumerate(reports) if r.start <= t < r.end), None)
            if ai is None:
                writer.write(img)
                continue
            rep = reports[ai]
            lt = t - rep.start
            if probs is not None and probs[ai] is not None:
                on = probs[ai][lt] > 0.5
            else:
                on = rep.active[lt]
            # draw only the worst `max_labels` faults per frame (always the crash cause)
            score = probs[ai][lt] if probs is not None and probs[ai] is not None else rep.severity[lt]
            order = [FAULTS[j] for j in np.argsort(-np.asarray(score)) if on[j]]
            if rep.cause in order:
                order.remove(rep.cause)
                order.insert(0, rep.cause)
            here = order[:max_labels]
            crash_text = None
            if rep.crash is not None and t >= rep.crash and rep.cause and rep.cause not in here:
                here.append(rep.cause)  # keep the cause circled through the fall
            if rep.crash is not None and t >= rep.crash:
                crash_text = f"CRASH at {rep.crash / raw.fps:.1f}s: {FT.get(rep.cause, rep.cause)}"
            elif rep.cause_onset is not None and t >= rep.cause_onset and rep.cause in here:
                crash_text = f"Going wrong: {FT[rep.cause]}"
            frame = draw_frame(img.copy(), kp, cf, here, rep, t, verdicts[ai], crash_text)
            draw_timeline(frame, rep, t, lt / max(1, rep.end - rep.start))
            writer.write(frame)
            # freeze on the crash frame with the cause circled big
            if rep.crash is not None and t == rep.crash and i == rep.crash * step:
                cause_here = [rep.cause] if rep.cause else here
                fz = draw_frame(img.copy(), kp, cf, cause_here, rep, t, verdicts[ai],
                                f"CRASH: {FT.get(rep.cause, rep.cause)}", big=True)
                draw_timeline(fz, rep, t, lt / max(1, rep.end - rep.start))
                for _ in range(int(freeze_s * fps)):
                    writer.write(fz)
    cap.release()
    if writer is not None:
        writer.release()
    return out_path
