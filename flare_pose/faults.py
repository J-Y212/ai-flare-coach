"""Per-frame, per-body-part fault detection and crash-point localisation.

For every frame of an attempt we check measurable faults on specific joints
(heights are in torso lengths above the running floor estimate, see segment.py):

  fault            joints circled          rule (per frame)
  hips_low         both hips               mid-hip height < hip_low
  left_leg_low     left knee + ankle       left ankle height < leg_low
  right_leg_low    right knee + ankle      right ankle height < leg_low
  left_knee_bent   left knee               left knee angle < knee_deg
  right_knee_bent  right knee              right knee angle < knee_deg
  legs_closed      both ankles             ankle distance < split
  arm_bent         support elbow           elbow of the lower (support) hand < elbow_deg

The crash point of a failed attempt is the first frame, after the attempt has
started, where the body hits the floor (hips or a knee near floor level) or,
failing that, where the flare posture ends. The *cause* is the fault that was
active most in the `lookback_s` seconds before the crash, ties broken by which
began first, so "the hips dropped too low and that's what ended it" is
reported at the frame it started to go wrong.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .segment import (L_ANK, L_HIP, L_KNE, L_SHO, L_WRI, R_ANK, R_HIP, R_KNE, R_SHO, R_WRI,
                      SegmentRules, _knee_angle, _runs, clean_track, frame_features)

L_ELB, R_ELB = 7, 8

FAULTS = ["hips_low", "left_leg_low", "right_leg_low", "left_knee_bent", "right_knee_bent",
          "legs_closed", "arm_bent"]

# Body-part groups for blame: the model picks the group, the side comes from the
# measurements (which leg / knee is actually lower / more bent).
GROUPS = ["hips_low", "leg_low", "knee_bent", "legs_closed", "arm_bent"]
FAULT_GROUP = [0, 1, 1, 2, 2, 3, 4]


def group_of(fault):
    return GROUPS[FAULT_GROUP[FAULTS.index(fault)]]


# index permutation of FAULTS under a left/right mirror (for flip augmentation)
FAULT_FLIP = [0, 2, 1, 4, 3, 5, 6]

FAULT_JOINTS = {
    "hips_low": [L_HIP, R_HIP],
    "left_leg_low": [L_KNE, L_ANK],
    "right_leg_low": [R_KNE, R_ANK],
    "left_knee_bent": [L_KNE],
    "right_knee_bent": [R_KNE],
    "legs_closed": [L_ANK, R_ANK],
    "arm_bent": [],  # filled per frame with the support elbow
}

FAULT_TEXT = {
    "hips_low": "Hips dropping too low",
    "left_leg_low": "Left leg not high enough",
    "right_leg_low": "Right leg not high enough",
    "left_knee_bent": "Left knee bent",
    "right_knee_bent": "Right knee bent",
    "legs_closed": "Legs too close together",
    "arm_bent": "Support arm bending",
}

FAULT_TIPS = {
    "hips_low": "Push tall through the support arm and lift the hips toward shoulder height.",
    "left_leg_low": "Swing the left leg higher; keep it level with the hips as it passes the hands.",
    "right_leg_low": "Swing the right leg higher; keep it level with the hips as it passes the hands.",
    "left_knee_bent": "Lock the left knee and point the toes.",
    "right_knee_bent": "Lock the right knee and point the toes.",
    "legs_closed": "Open the legs into a wide V so they clear the hands.",
    "arm_bent": "Keep the support arm straight and locked; lean the shoulders back over the hand.",
}


@dataclass
class FaultRules:
    hip_low: float = 0.8
    leg_low: float = 0.5
    knee_deg: float = 125.0      # inverted-pose knee angles are noisy; only clear bends count
    split: float = 0.8
    elbow_deg: float = 140.0  # support elbow
    floor_touch: float = 0.25    # hips / knee this close to the floor = crash
    lookback_s: float = 0.6
    # How likely each fault is to *end* a flare (coaching prior): a collapsing arm,
    # dropping hips or legs dragging low stop the rotation; bent knees or a narrow
    # split mostly cost style and momentum. Order follows FAULTS.
    crash_weight: tuple = (1.0, 1.0, 1.0, 0.5, 0.5, 0.7, 1.0)
    min_fault_s: float = 0.15    # ignore faults shorter than this (pose jitter)


@dataclass
class FaultReport:
    start: int                    # attempt frames [start, end) in the track
    end: int
    fps: float
    active: np.ndarray            # (end-start, len(FAULTS)) bool, per frame
    severity: np.ndarray          # (end-start, len(FAULTS)) float >= 0 (how far past the threshold)
    support_elbow: np.ndarray     # (end-start,) joint index of the support elbow
    crash: int | None = None      # absolute frame index of the crash, None if no crash
    crash_kind: str = ""          # "floor_contact" or "posture_lost"
    cause: str | None = None      # fault name blamed for the crash
    cause_onset: int | None = None  # absolute frame where the cause started
    summary: dict = field(default_factory=dict)  # fault -> fraction of frames active

    def joints(self, t_abs, fault):
        """Joints to circle for `fault` at absolute frame t_abs."""
        if fault == "arm_bent":
            return [int(self.support_elbow[t_abs - self.start])]
        return FAULT_JOINTS[fault]


def _angle(k, a, b, c):
    return _knee_angle(k, a, b, c)


def _debounce(mask, n):
    out = np.zeros_like(mask)
    for s, e in _runs(mask):
        if e - s >= n:
            out[s:e] = True
    return out


def per_frame(k, fps, rules: FaultRules = FaultRules(), seg: SegmentRules = SegmentRules()):
    """Fault booleans and severities for every frame of a cleaned track (T, 17, 2)."""
    f = frame_features(k, fps, seg)
    s, floor = f["torso_px"], None
    hip_y = np.nanmean(k[:, [L_HIP, R_HIP]], axis=1)[:, 1]
    floor = hip_y + f["hip_h"] * s  # recover the floor line used by frame_features

    def h(y):
        return (floor - y) / s

    ankL, ankR = h(k[:, L_ANK, 1]), h(k[:, R_ANK, 1])
    kneL, kneR = _angle(k, L_HIP, L_KNE, L_ANK), _angle(k, R_HIP, R_KNE, R_ANK)
    elbL, elbR = _angle(k, L_SHO, L_ELB, L_WRI), _angle(k, R_SHO, R_ELB, R_WRI)
    wl, wr = h(k[:, L_WRI, 1]), h(k[:, R_WRI, 1])
    left_support = np.nan_to_num(wl, nan=9) <= np.nan_to_num(wr, nan=9)
    elb = np.where(left_support, elbL, elbR)
    support_elbow = np.where(left_support, L_ELB, R_ELB)

    sev = np.stack([
        rules.hip_low - f["hip_h"],
        rules.leg_low - ankL,
        rules.leg_low - ankR,
        (rules.knee_deg - kneL) / 45.0,
        (rules.knee_deg - kneR) / 45.0,
        rules.split - f["split"],
        (rules.elbow_deg - elb) / 45.0,
    ], axis=1)
    # The pose model often puts both ankles (and knees) on the same leg. Then the
    # other leg is not seen at all: don't judge per-side leg height or the split.
    merged = np.nan_to_num(f["split"], nan=0) < 0.2
    sev[merged, 1] = sev[merged, 2] = sev[merged, 5] = np.nan
    sev = np.nan_to_num(sev, nan=-1.0)
    active = sev > 0
    n = max(1, int(rules.min_fault_s * fps))
    for j in range(active.shape[1]):
        active[:, j] = _debounce(active[:, j], n)
    knee_h = np.fmin(h(k[:, L_KNE, 1]), h(k[:, R_KNE, 1]))
    touch = (np.nan_to_num(f["hip_h"], nan=9) < rules.floor_touch) | \
            (np.nan_to_num(knee_h, nan=9) < rules.floor_touch)
    return active, np.clip(sev, 0, None), support_elbow, touch, f


def analyse_attempt(kpts, conf, fps, start, end, success: bool, rules: FaultRules = FaultRules(),
                    seg: SegmentRules = SegmentRules(), track=None, cache=None, core=None):
    """FaultReport for one attempt [start, end) of a raw track.

    `track`/`cache` let callers reuse the cleaned track and per-frame arrays
    across several attempts of the same video.
    """
    if cache is None:
        k = clean_track(kpts, conf) if track is None else track
        cache = per_frame(k, fps, rules, seg)
    active, sev, sup, touch, f = cache
    pad = int(seg.pad_s * fps)
    if core is not None and core[0] is not None:
        core_s, core_e = int(core[0]), int(core[1])
    else:
        core_s, core_e = min(start + pad, end - 1), max(start + 1, end - pad)
    rep = FaultReport(start, end, fps, active[start:end].copy(), sev[start:end].copy(),
                      sup[start:end].copy())
    # entry / exit padding (standing up, sitting down) is not part of the move
    rep.active[:core_s - start] = False
    rep.active[core_e - start:] = False
    rep.summary = {name: float(rep.active[pad:len(rep.active) - pad, j].mean())
                   if len(rep.active) > 2 * pad else float(rep.active[:, j].mean())
                   for j, name in enumerate(FAULTS)}
    if success:
        return rep
    # crash: first floor contact after the attempt got going, else end of posture
    warm = core_s + int(0.3 * fps)
    hits = np.where(touch[warm:end])[0]
    if len(hits):
        rep.crash, rep.crash_kind = warm + int(hits[0]), "floor_contact"
    else:
        rep.crash, rep.crash_kind = core_e, "posture_lost"
    lb = max(start, rep.crash - int(rules.lookback_s * fps))
    act = np.zeros_like(active)
    act[start:end] = rep.active
    win = act[lb:rep.crash + 1]
    if win.size and win.any():
        # A fault that was already there during the good circles (e.g. slightly bent
        # knees all along) did not cause the crash; blame what got worse before it.
        before = act[core_s:lb]
        base = before.mean(0) if len(before) >= int(0.3 * fps) else np.zeros(act.shape[1])
        sev_w = (sev[lb:rep.crash + 1] * win).mean(0)
        score = (win.mean(0) - base) + 0.5 * sev_w
        if not (win.any(0) & (score > 0)).any():
            score = win.mean(0) + 0.5 * sev_w
        cw = np.asarray(rules.crash_weight)
        score = np.where(score > 0, score * cw, score / cw)
        score = np.where(win.any(0), score, -np.inf)
        j = int(np.argmax(score))
        rep.cause = FAULTS[j]
        # walk back to where this fault began
        # last frame in the window where it was active, then back to where that run began
        t = lb + int(np.where(win[:, j])[0][-1])
        while t > start and act[t - 1, j]:
            t -= 1
        rep.cause_onset = int(t)
    else:
        # nothing measurable crossed a threshold: blame the worst near-miss
        j = int(np.argmax(sev[lb:rep.crash + 1].mean(0))) if rep.crash >= lb else 0
        rep.cause, rep.cause_onset = FAULTS[j], lb
    return rep


def resample_bool(a, n=64):
    """(T, F) bool -> (n, F) bool by nearest frame."""
    if len(a) == 0:
        return np.zeros((n, a.shape[1]), bool)
    idx = np.clip(np.round(np.linspace(0, len(a) - 1, n)).astype(int), 0, len(a) - 1)
    return a[idx]
