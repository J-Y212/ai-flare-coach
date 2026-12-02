"""Find flare attempts in a long pose track and label them automatically.

Input is the raw per-frame keypoints of a whole video (RawPose: pixel coords,
y down, NaN when nobody was detected). Everything here is pure numpy so it can
be tested and tuned without the pose model.

How an attempt is found
-----------------------
A flare is the only common move where, at the same time,
  * a hand is on the floor (a wrist is at floor level),
  * both feet are off the floor and the legs are split,
  * the head and shoulders stay off the floor (unlike windmills / headspins),
  * and the legs swing around the body periodically.
Per frame we measure these in torso lengths relative to a running estimate of
the floor (the lowest the body gets in the surrounding seconds), mark "flare
posture" frames, join them into runs and keep the runs that last long enough.

How an attempt is labelled
--------------------------
`rotations` is the number of leg-swing cycles (the ankles' sideways offset from
the hips crosses zero twice per circle; this works from side and front views).
Mistake tags (thresholds are in torso lengths and can be tuned in LabelRules):
  * short      : fewer than `min_rotations` circles before the posture breaks
  * hips_low   : hips stay low (median hip height above the floor too small)
  * bent_legs  : median knee angle below `knee_deg`
  * legs_closed: median ankle-to-ankle distance below `split`
success = not short and not hips_low. bent_legs / legs_closed are style faults
that do not by themselves make an attempt fail.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .process import fix_left_right_swaps, gaussian_smooth, interpolate_missing

NOSE, L_SHO, R_SHO, L_WRI, R_WRI = 0, 5, 6, 9, 10
L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 11, 12, 13, 14, 15, 16


@dataclass
class SegmentRules:
    hand_floor: float = 0.45     # a wrist within this many torso lengths of the floor
    feet_up: float = 0.15        # both ankles at least this high (low: side views, sweeping leg)
    leg_up: float = 0.6          # ...or one ankle this high instead of the split test (the pose
                                 # model often puts both ankles on the raised leg, split ~ 0)
    head_up: float = 0.35        # nose / shoulders at least this high
    split: float = 0.7           # ankle distance for "legs apart" in the posture test
    min_len_s: float = 0.6       # shortest run kept as an attempt
    merge_gap_s: float = 0.6     # join runs separated by less than this
    pad_s: float = 0.4           # context added before/after (entry and exit)
    floor_win_s: float = 2.0     # window for the running floor estimate
    min_cycles: float = 0.75     # at least this much leg swing to count as an attempt
    cut_jump: float = 2.5        # mid-hip jump (torso lengths) between frames that marks a scene cut
    cut_scale: float = 3.0       # ...or a sudden change of body size by this factor


@dataclass
class LabelRules:
    min_rotations: float = 2.0
    hip_height: float = 0.9      # median hip height above floor, torso lengths
    knee_deg: float = 150.0
    split: float = 1.1


@dataclass
class Attempt:
    start: int                   # frame index in the source track (inclusive)
    end: int                     # exclusive
    fps: float
    rotations: float
    hip_height: float
    knee_deg: float
    split: float
    success: bool
    tags: list = field(default_factory=list)
    core_start: int | None = None  # the flare itself, without the entry/exit padding
    core_end: int | None = None

    @property
    def start_s(self):
        return self.start / self.fps

    @property
    def end_s(self):
        return self.end / self.fps

    def to_dict(self):
        d = asdict(self)
        d.update(start_s=round(self.start_s, 2), end_s=round(self.end_s, 2), tags=";".join(self.tags))
        return d


# ----------------------------------------------------------------------------
def _rolling(x, w, fn):
    """Centered rolling statistic over a 1D array with NaNs, window w frames."""
    T, h = len(x), max(1, w // 2)
    out = np.full(T, np.nan)
    for t in range(T):
        seg = x[max(0, t - h): t + h + 1]
        if np.isfinite(seg).any():
            out[t] = fn(seg[np.isfinite(seg)])
    return out


def _runs(mask):
    """(start, end) of True runs, end exclusive."""
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _knee_angle(k, hip, knee, ank):
    a, b = k[:, hip] - k[:, knee], k[:, ank] - k[:, knee]
    cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def clean_track(kpts, conf, conf_thr=0.3, max_gap=8):
    """Low-confidence joints -> NaN, undo L/R swaps, fill short gaps only."""
    k = np.asarray(kpts, float).copy()
    c = np.asarray(conf, float)
    k[(c < conf_thr) | ~np.isfinite(c)] = np.nan
    k, c, _ = fix_left_right_swaps(k, np.where(np.isnan(k[..., 0]), 0.0, c))
    filled, _ = interpolate_missing(k.copy()) if np.isfinite(k).any() else (k, None)
    # only accept interpolation across short gaps
    miss = np.isnan(k[..., 0])
    for j in range(k.shape[1]):
        for s, e in _runs(miss[:, j]):
            if e - s <= max_gap and s > 0 and e < len(k):
                k[s:e, j] = filled[s:e, j]
    return k


def frame_features(k, fps, rules: SegmentRules = SegmentRules()):
    """Per-frame posture features in torso lengths (heights measured up from the floor)."""
    hip = np.nanmean(k[:, [L_HIP, R_HIP]], axis=1)
    sho = np.nanmean(k[:, [L_SHO, R_SHO]], axis=1)
    torso = np.linalg.norm(sho - hip, axis=-1)
    w = max(3, int(rules.floor_win_s * fps))
    s = _rolling(torso, 3 * w, lambda v: np.percentile(v, 90))
    lowest = np.nanmax(k[..., 1], axis=1) if np.isfinite(k).any() else np.full(len(k), np.nan)
    floor = _rolling(lowest, w, lambda v: np.percentile(v, 90))

    def h(y):
        return (floor - y) / s

    f = dict(
        torso_px=s,
        hand_h=np.fmin(h(k[:, L_WRI, 1]), h(k[:, R_WRI, 1])),
        feet_h=np.fmin(h(k[:, L_ANK, 1]), h(k[:, R_ANK, 1])),
        feet_hi=np.fmax(h(k[:, L_ANK, 1]), h(k[:, R_ANK, 1])),
        head_h=np.fmin(h(k[:, NOSE, 1]), h(sho[:, 1])),
        hip_h=h(hip[:, 1]),
        split=np.linalg.norm(k[:, L_ANK] - k[:, R_ANK], axis=-1) / s,
        knee=np.nanmean(np.stack([_knee_angle(k, L_HIP, L_KNE, L_ANK),
                                  _knee_angle(k, R_HIP, R_KNE, R_ANK)]), axis=0),
        # sideways offset of the feet from the hips; one circle = one oscillation
        swing=(np.nanmean(k[:, [L_ANK, R_ANK], 0], axis=1) - hip[:, 0]) / s,
    )
    return f


def count_cycles(x, fps, min_amp=0.3):
    """Number of oscillations of a 1D signal (zero crossings / 2 after detrending)."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.sum() < 4:
        return 0.0
    t = np.arange(len(x))
    x = np.interp(t, t[ok], x[ok])
    x = gaussian_smooth(x[:, None, None], max(1.0, fps / 15))[:, 0, 0]
    x = x - gaussian_smooth(x[:, None, None], fps * 0.8)[:, 0, 0]   # remove slow drift
    # hysteresis so jitter around zero is not counted
    state, flips = 0, 0
    for v in x:
        if v > min_amp / 2 and state <= 0:
            flips += state != 0
            state = 1
        elif v < -min_amp / 2 and state >= 0:
            flips += state != 0
            state = -1
    return (flips + 1) / 2.0 if state != 0 else 0.0


def scene_cuts(kpts, conf, rules: SegmentRules = SegmentRules(), conf_thr=0.3, fps=15.0):
    """Bool (T,) True at frame t when t starts a new shot (edited videos).

    Detected from the pose alone: between consecutive frames the dancer's hips
    teleport by more than `cut_jump` body sizes, or the body size changes by more
    than `cut_scale` times. Body size is a robust one (90th percentile of the torso
    over ~1 s on each side), because the torso itself foreshortens a lot when it
    spins. Pass `video_cuts` to find_attempts for pixel-based cuts instead.
    """
    k = np.asarray(kpts, float).copy()
    k[np.asarray(conf) < conf_thr] = np.nan
    T = len(k)
    cut = np.zeros(T, bool)
    if T < 3:
        return cut
    with np.errstate(invalid="ignore"):
        hip = np.nanmean(k[:, [L_HIP, R_HIP]], axis=1)
        sho = np.nanmean(k[:, [L_SHO, R_SHO]], axis=1)
    torso = np.linalg.norm(sho - hip, axis=-1)
    w = max(3, int(fps))

    def p90(v):
        v = v[np.isfinite(v)]
        return np.percentile(v, 90) if len(v) else np.nan

    size_before = np.array([p90(torso[max(0, t - w):t]) for t in range(T)])  # frames before t
    size_after = np.array([p90(torso[t:t + w]) for t in range(T)])           # frames from t on
    with np.errstate(invalid="ignore", divide="ignore"):
        ref = np.fmax(size_before[1:], size_after[1:])
        jump = np.linalg.norm(hip[1:] - hip[:-1], axis=-1) / ref
        ratio = np.fmax(size_before[1:], size_after[1:]) / np.fmin(size_before[1:], size_after[1:])
        ratio = np.nan_to_num(ratio, nan=1.0)
        cut[1:] = (jump > rules.cut_jump) | (ratio > rules.cut_scale)
    # keep only the first frame of each run of flagged frames
    cut[1:] &= ~cut[:-1]
    return cut


def find_attempts(kpts, conf, fps, seg: SegmentRules = SegmentRules(),
                  lab: LabelRules = LabelRules(), conf_thr=0.3):
    """Return (list[Attempt], features dict) for one whole-video track."""
    k = clean_track(kpts, conf, conf_thr)
    f = frame_features(k, fps, seg)
    with np.errstate(invalid="ignore"):
        posture = ((f["hand_h"] < seg.hand_floor) & (f["feet_h"] > seg.feet_up)
                   & (f["head_h"] > seg.head_up)
                   & ((f["split"] > seg.split) | (f["feet_hi"] > seg.leg_up)))
    # majority filter over ~0.2 s to remove single-frame flicker
    w = max(1, int(0.2 * fps))
    posture = np.convolve(posture.astype(float), np.ones(w) / w, mode="same") > 0.5

    # never let an attempt run across a scene cut in edited videos
    cuts = scene_cuts(kpts, conf, seg, conf_thr, fps)
    cut_at = np.where(cuts)[0]
    pieces = []
    for s, e in _runs(posture):
        inner = [c for c in cut_at if s < c < e]
        for a, b in zip([s] + inner, inner + [e]):
            pieces.append((a, b))
    runs, gap = [], int(seg.merge_gap_s * fps)
    for s, e in pieces:
        if runs and s - runs[-1][1] <= gap and not ((cut_at > runs[-1][0]) & (cut_at <= s)).any():
            runs[-1] = (runs[-1][0], e)
        else:
            runs.append((s, e))

    T, pad, out = len(k), int(seg.pad_s * fps), []
    for s, e in runs:
        if e - s < seg.min_len_s * fps:
            continue
        cyc = count_cycles(f["swing"][s:e], fps)
        if cyc < seg.min_cycles:
            continue
        med = lambda a: float(np.nanmedian(a[s:e])) if np.isfinite(a[s:e]).any() else float("nan")
        hip_h, knee, split = med(f["hip_h"]), med(f["knee"]), med(f["split"])
        tags = []
        if cyc < lab.min_rotations:
            tags.append("short")
        if hip_h < lab.hip_height:
            tags.append("hips_low")
        if knee < lab.knee_deg:
            tags.append("bent_legs")
        if split < lab.split:
            tags.append("legs_closed")
        success = "short" not in tags and "hips_low" not in tags
        prev_cut = cut_at[cut_at <= s]
        next_cut = cut_at[cut_at >= e]
        a0 = max(0, s - pad, int(prev_cut[-1]) if len(prev_cut) else 0)
        a1 = min(T, e + pad, int(next_cut[0]) if len(next_cut) else T)
        out.append(Attempt(a0, a1, fps, cyc, hip_h, knee, split, success, tags,
                           core_start=int(s), core_end=int(e)))
    return out, f


TAGS = ["short", "hips_low", "bent_legs", "legs_closed"]
