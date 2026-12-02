"""Per-frame body-part faults, crash localisation and rendering on synthetic tracks."""
import numpy as np

from flare_pose.faults import FAULT_FLIP, FAULTS, analyse_attempt
from flare_pose.segment import find_attempts
from tests.test_segment import FLOOR, TORSO, flare_frame, standing


def crash_track(fps=30.0, cycle_s=0.8, good_cycles=1.5, drop_s=0.6, fault="hips", seed=0):
    """Good flare, then one body part goes wrong, then the body hits the floor."""
    rng = np.random.default_rng(seed)
    frames = [standing() for _ in range(int(1.0 * fps))]
    n_good, n_drop = int(good_cycles * cycle_s * fps), int(drop_s * fps)
    ph = lambda i: 2 * np.pi * i / (cycle_s * fps)
    frames += [flare_frame(ph(i)) for i in range(n_good)]
    onset = len(frames)
    for i in range(n_drop):
        u = i / n_drop
        if fault == "hips":
            frames.append(flare_frame(ph(n_good + i), hip_h=1.3 - 1.25 * u))
        else:  # left leg sags to the floor while the hips stay up
            p = flare_frame(ph(n_good + i))
            p[15, 1] = FLOOR - (1.2 - 1.15 * u) * TORSO
            p[13, 1] = (p[11, 1] + p[15, 1]) / 2
            frames.append(p)
    crash = len(frames)
    # body on the floor
    lying = flare_frame(0.0, hip_h=0.05)
    lying[[13, 14], 1] = FLOOR - 5
    last = frames[-1]
    frames += [last + (lying - last) * (i + 1) / 5 for i in range(5)]  # fall over ~0.17 s
    frames += [lying] * int(0.5 * fps)
    frames += [standing() for _ in range(int(1.0 * fps))]
    k = np.array(frames) + rng.normal(0, 1.0, (len(frames), 17, 2))
    return k, np.full(k.shape[:2], 0.9), fps, onset, crash


def _attempt_report(k, c, fps):
    att, _ = find_attempts(k, c, fps)
    assert att, "attempt not detected"
    a = att[0]
    return a, analyse_attempt(k, c, fps, a.start, a.end, success=False)


def test_hip_drop_is_blamed_on_hips():
    k, c, fps, onset, crash = crash_track(fault="hips")
    a, r = _attempt_report(k, c, fps)
    assert r.cause == "hips_low"
    assert onset - 3 <= r.cause_onset <= crash
    assert r.crash is not None and onset <= r.crash <= crash + int(0.6 * fps)
    assert r.joints(r.cause_onset, "hips_low") == [11, 12]


def test_left_leg_sag_is_blamed_on_left_leg():
    k, c, fps, onset, crash = crash_track(fault="left_leg")
    a, r = _attempt_report(k, c, fps)
    assert r.cause == "left_leg_low"
    col = FAULTS.index("left_leg_low")
    assert r.active[:, col].any() and not r.active[:, FAULTS.index("right_leg_low")].any()
    assert r.joints(r.cause_onset, "left_leg_low") == [13, 15]


def test_clean_flare_has_no_faults():
    from tests.test_segment import track
    k, c, fps, _ = track(n_cycles=3)
    att, _ = find_attempts(k, c, fps)
    r = analyse_attempt(k, c, fps, att[0].start, att[0].end, success=True)
    pad = int(0.4 * fps) + 3
    assert not r.active[pad:-pad].any(), {f: r.active[pad:-pad, j].mean() for j, f in enumerate(FAULTS)}
    assert r.crash is None


def test_fault_flip_is_an_involution():
    assert [FAULT_FLIP[i] for i in FAULT_FLIP] == list(range(len(FAULTS)))
    assert FAULTS[FAULT_FLIP[FAULTS.index("left_leg_low")]] == "right_leg_low"


def test_render_writes_video(tmp_path):
    import cv2

    from flare_pose.extract import RawPose
    from flare_pose.render import render
    from flare_pose.skeleton import SKELETON_EDGES
    k, c, fps, onset, crash = crash_track(fault="hips")
    H, W = 600, 800
    vid = tmp_path / "in.mp4"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for p in k:
        img = np.full((H, W, 3), 60, np.uint8)
        for a, b in SKELETON_EDGES:
            cv2.line(img, tuple(p[a].astype(int)), tuple(p[b].astype(int)), (200, 200, 200), 3)
        w.write(img)
    w.release()
    raw = RawPose(k, c, fps, (H, W), np.zeros(len(k), int))
    a, r = _attempt_report(k, c, fps)
    out = tmp_path / "out.mp4"
    render(vid, raw, [r], ["Attempt 1: FAIL"], out)
    cap = cv2.VideoCapture(str(out))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert n >= (a.end - a.start) + int(1.0 * fps)  # attempt frames + crash freeze
