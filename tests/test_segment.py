"""Tests for automatic attempt detection and labelling (segment.py) on synthetic tracks."""
import numpy as np

from flare_pose.segment import count_cycles, find_attempts

FLOOR, TORSO = 500.0, 100.0


def standing(x=300.0):
    p = np.zeros((17, 2))
    p[:, 0] = x
    ys = {0: 320, 1: 315, 2: 315, 3: 318, 4: 318, 5: 380, 6: 380, 7: 330, 8: 330, 9: 300,
          10: 300, 11: 320, 12: 320, 13: 410, 14: 410, 15: 500, 16: 500}
    for j, y in ys.items():
        p[j, 1] = y
    p[[5, 7, 9, 11, 13, 15], 0] -= 20
    p[[6, 8, 10, 12, 14, 16], 0] += 20
    p[5, 1] = p[6, 1] = 500 - 280
    p[0, 1] = 500 - 320
    p[[1, 2], 1], p[[3, 4], 1] = 500 - 325, 500 - 322
    p[[7, 8], 1], p[[9, 10], 1] = 500 - 200, 500 - 130
    p[[11, 12], 1] = 500 - 180
    p[[13, 14], 1] = 500 - 90
    return p


def flare_frame(phase, hip_h=1.3, split=1.4, knee_bend=0.0):
    """Side view: hand on the floor, body leaning, legs swinging around."""
    p = np.zeros((17, 2))
    hx = 300.0
    p[9] = [hx, FLOOR]                 # support hand on floor
    p[10] = [hx + 40, FLOOR - 20]      # other hand near the floor
    sho = np.array([hx - 10, FLOOR - 140])
    p[5], p[6] = sho + [-8, 0], sho + [8, 0]
    p[7], p[8] = (p[5] + p[9]) / 2, (p[6] + p[10]) / 2
    p[0] = sho + [-30, -40]
    p[1:5] = p[0] + [[-5, -5], [5, -5], [-10, 0], [10, 0]]
    hip = np.array([hx + 60, FLOOR - hip_h * TORSO])
    if np.linalg.norm(hip - sho) < 1:
        hip = sho + [80, 0]
    p[11], p[12] = hip + [-8, 0], hip + [8, 0]
    c = hip + [160 * np.sin(phase), -10 * np.cos(phase)]
    p[15] = c + [-split * TORSO / 2, 0]
    p[16] = c + [split * TORSO / 2, 0]
    for k, (h, a) in enumerate([(11, 15), (12, 16)]):
        p[13 + k] = (p[h] + p[a]) / 2 + [0, knee_bend * TORSO]
    return p


def track(n_cycles=3.0, fps=30.0, cycle_s=0.8, pre_s=1.5, post_s=1.5, seed=0, **kw):
    rng = np.random.default_rng(seed)
    n = int(n_cycles * cycle_s * fps)
    frames = [standing() for _ in range(int(pre_s * fps))]
    frames += [flare_frame(2 * np.pi * i / (cycle_s * fps), **kw) for i in range(n)]
    frames += [standing() for _ in range(int(post_s * fps))]
    k = np.array(frames) + rng.normal(0, 1.0, (len(frames), 17, 2))
    return k, np.full(k.shape[:2], 0.9), fps, (int(pre_s * fps), int(pre_s * fps) + n)


def test_count_cycles():
    t = np.arange(150) / 30.0
    assert count_cycles(np.sin(2 * np.pi * t / 1.0), 30.0) == 5.0
    assert count_cycles(np.zeros(100), 30.0) == 0.0


def test_no_attempt_when_standing():
    k = np.array([standing() for _ in range(120)])
    att, _ = find_attempts(k, np.full(k.shape[:2], 0.9), 30.0)
    assert att == []


def test_detects_good_flare():
    k, c, fps, (s, e) = track(n_cycles=3)
    att, _ = find_attempts(k, c, fps)
    assert len(att) == 1
    a = att[0]
    assert a.start <= s + 5 and a.end >= e - 5
    assert 2.0 <= a.rotations <= 3.5
    assert a.success and a.tags == []


def test_short_attempt_fails():
    k, c, fps, _ = track(n_cycles=1.2)
    att, _ = find_attempts(k, c, fps)
    assert len(att) == 1 and not att[0].success and "short" in att[0].tags


def test_low_hips_fail():
    k, c, fps, _ = track(n_cycles=3, hip_h=0.7)
    att, _ = find_attempts(k, c, fps)
    assert len(att) == 1 and not att[0].success and "hips_low" in att[0].tags


def test_style_tags():
    k, c, fps, _ = track(n_cycles=3, split=0.9, knee_bend=0.6)
    att, _ = find_attempts(k, c, fps)
    assert len(att) == 1
    assert "legs_closed" in att[0].tags and "bent_legs" in att[0].tags
    assert att[0].success  # style faults alone do not fail the attempt


def test_detects_flare_with_merged_ankles():
    # pose models often put both ankles on the raised leg (split ~ 0); still a flare
    k, c, fps, (s, e) = track(n_cycles=3)
    k[s:e, 16] = k[s:e, 15]
    k[s:e, 14] = k[s:e, 13]
    att, _ = find_attempts(k, c, fps)
    assert len(att) == 1 and att[0].start <= s + 5 and att[0].end >= e - 5


def test_attempt_does_not_cross_scene_cut():
    from flare_pose.segment import scene_cuts
    k, c, fps, (s, e) = track(n_cycles=6)
    mid = (s + e) // 2
    k[mid:] += np.array([400.0, 0.0])  # camera cut: dancer jumps across the frame
    assert scene_cuts(k, c)[mid]
    att, _ = find_attempts(k, c, fps)
    assert len(att) == 2
    assert all(not (a.start < mid < a.end - 1) for a in att)
