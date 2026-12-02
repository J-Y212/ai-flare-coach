"""Tests on synthetic flare-like sequences (no pose model needed).

Run:  python -m pytest tests -q
"""
import numpy as np
import pytest

from flare_pose.extract import extract_keypoints, rotate_frame, unrotate_points
from flare_pose.process import keypoints_to_tensor
from flare_pose.skeleton import FLIP_PERM, L_HIP, L_SHO, R_HIP, R_SHO

# Upright T-ish pose in body units, y-up, pelvis at origin, torso length 1.
BODY = np.array([
    [0.0, 1.45], [-0.08, 1.52], [0.08, 1.52], [-0.15, 1.48], [0.15, 1.48],   # face (left = -x)
    [-0.25, 1.0], [0.25, 1.0], [-0.7, 1.1], [0.6, 0.6], [-1.1, 1.2], [0.8, 0.2],  # arms (asymmetric)
    [-0.15, 0.0], [0.15, 0.0], [-0.6, -0.8], [0.3, -0.9], [-1.0, -1.6], [0.4, -1.8],  # legs
])


def make_flare(T=90, fps=30.0, px=80.0, turns=1.0, center=(320, 240), drift=(2.0, 0.0), seed=0):
    """Body spinning `turns` full circles about the pelvis while drifting, in image px (y down)."""
    rng = np.random.default_rng(seed)
    ang = np.linspace(0, 2 * np.pi * turns, T)
    out = np.zeros((T, 17, 2))
    for t, a in enumerate(ang):
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        p = BODY @ R.T * px
        p[:, 1] *= -1  # y-up -> image y-down
        out[t] = p + np.array(center) + np.array(drift) * t
    out += rng.normal(0, 0.5, out.shape)
    conf = np.full((T, 17), 0.9)
    return out, conf, fps, ang


def test_shape_and_dtype():
    k, c, fps, _ = make_flare(T=90)
    r = keypoints_to_tensor(k, c, fps)
    assert r["tensor"].shape == (64, 17, 4)
    assert r["tensor"].dtype == np.float32
    assert np.isfinite(r["tensor"]).all()


@pytest.mark.parametrize("T", [20, 64, 200])
def test_any_length_resamples_to_64(T):
    k, c, fps, _ = make_flare(T=T)
    assert keypoints_to_tensor(k, c, fps)["tensor"].shape == (64, 17, 4)


def test_centered_and_scaled():
    k, c, fps, _ = make_flare()
    x = keypoints_to_tensor(k, c, fps, smooth_sigma=0)["tensor"][..., :2]
    mid_hip = (x[:, L_HIP] + x[:, R_HIP]) / 2
    mid_sho = (x[:, L_SHO] + x[:, R_SHO]) / 2
    assert np.abs(mid_hip).max() < 1e-3
    torso = np.linalg.norm(mid_sho - mid_hip, axis=-1)
    assert np.allclose(torso, 1.0, atol=0.03)
    # Scale is independent of how big the dancer is in the frame.
    k2, c2, _, _ = make_flare(px=200.0)
    x2 = keypoints_to_tensor(k2, c2, fps, smooth_sigma=0)["tensor"][..., :2]
    assert np.abs(x - x2).max() < 0.03


def test_y_points_up_and_inversion_is_visible():
    k, c, fps, ang = make_flare(turns=0.5)  # ends fully inverted
    r = keypoints_to_tensor(k, c, fps, smooth_sigma=0)
    x = r["tensor"]
    head_first, head_last = x[0, 0, 1], x[-1, 0, 1]
    assert head_first > 1.0 and head_last < -1.0
    assert np.isclose(r["torso_angle"][0], np.pi / 2, atol=0.05)
    assert np.isclose(abs(r["torso_angle"][-1]), np.pi / 2, atol=0.05) and r["torso_angle"][-1] < 0


def test_full_spin_torso_angle_wraps_smoothly():
    k, c, fps, _ = make_flare(turns=1.5)
    a = np.unwrap(keypoints_to_tensor(k, c, fps)["torso_angle"])
    assert np.isclose(a[-1] - a[0], 3 * np.pi, atol=0.1)
    assert (np.diff(a) > 0).all()


def test_left_right_swaps_are_undone():
    k, c, fps, _ = make_flare(T=120, turns=2)
    clean = keypoints_to_tensor(k, c, fps)["tensor"]
    rng = np.random.default_rng(1)
    bad = k.copy()
    legs = [11, 12, 13, 14, 15, 16]
    flipped_legs = [FLIP_PERM[j] for j in legs]
    arms = [5, 6, 7, 8, 9, 10]
    flipped_arms = [FLIP_PERM[j] for j in arms]
    for t in rng.choice(np.arange(1, 120), 25, replace=False):
        bad[t, legs] = k[t, flipped_legs]
    for t in rng.choice(np.arange(1, 120), 15, replace=False):
        bad[t, arms] = k[t, flipped_arms]
    r = keypoints_to_tensor(bad, c, fps)
    assert r["swaps"].sum() == 40
    assert np.abs(r["tensor"] - clean).max() < 1e-5
    # Without the fix the output is visibly wrong.
    raw = keypoints_to_tensor(bad, c, fps, fix_swaps=False)["tensor"]
    assert np.abs(raw - clean).max() > 0.5


def test_dropouts_are_interpolated_and_flagged():
    k, c, fps, _ = make_flare()
    c = c.copy()
    c[30:40, 15] = 0.05           # left ankle lost for 10 frames
    c[:, 3] = 0.0                 # left ear never seen
    k[50, 9] = np.nan             # NaN wrist in one frame
    r = keypoints_to_tensor(k, c, fps)
    assert np.isfinite(r["tensor"]).all()
    assert not r["visible"][:, 3].any() and np.all(r["tensor"][:, 3] == 0)
    t_mid = int(round(35 / 89 * 63))
    assert not r["visible"][t_mid, 15]
    assert r["visible"][0, 15]


def test_torso_alignment_removes_spin():
    k, c, fps, _ = make_flare(turns=1.0)
    x = keypoints_to_tensor(k, c, fps, align="torso", smooth_sigma=0)["tensor"][..., :2]
    # Every frame should now look like the upright reference body.
    assert np.abs(x - BODY[None]).max() < 0.05


def test_velocity_units():
    # Pure translation, no spin: with center="clip" vx should equal drift speed.
    k, c, fps, _ = make_flare(turns=0.0, drift=(4.0, 0.0), px=100.0)
    r = keypoints_to_tensor(k, c, fps, center="clip")
    vx = r["tensor"][5:-5, :, 2]
    expected = 4.0 * fps / (100.0 * 1.0)  # px/frame * frames/s / px-per-torso
    assert np.isclose(np.median(vx), expected, rtol=0.02)
    assert np.allclose(vx, expected, rtol=0.15)  # per-joint jitter from 0.5 px noise
    # center="frame" removes the travel, so velocities are ~0.
    r2 = keypoints_to_tensor(k, c, fps, center="frame")
    assert np.abs(r2["tensor"][..., 2:]).max() < 0.2


def test_missing_torso_raises():
    k, c, fps, _ = make_flare()
    c[:, [5, 6, 11, 12]] = 0
    with pytest.raises(ValueError):
        keypoints_to_tensor(k, c, fps)


# ---------------------------------------------------------------------------
# rotation search in extract.py, with a fake pose model
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_rotate_unrotate_roundtrip(k):
    H, W = 120, 200
    img = np.zeros((H, W, 3), np.uint8)
    img[17, 151] = 255
    rot = rotate_frame(img, k)
    yy, xx = np.argwhere(rot[..., 0] == 255)[0]
    back = unrotate_points(np.array([[xx, yy]], float), k, (H, W))
    assert np.allclose(back, [[151, 17]])


def _render(kpts, hw):
    """Encode keypoints into an image: pixel value j+1 marks joint j."""
    img = np.zeros(hw + (3,), np.uint8)
    for j, (x, y) in enumerate(kpts):
        img[int(round(y)), int(round(x)), 0] = j + 1
    return img


class UprightOnlyModel:
    """Fake estimator: finds the joints exactly, but is only confident when the
    body is upright in the image it sees (like real models trained on upright people)."""

    def __init__(self):
        self.calls = 0

    def __call__(self, frame):
        self.calls += 1
        kp = np.full((17, 2), np.nan)
        for j in range(17):
            hits = np.argwhere(frame[..., 0] == j + 1)
            if len(hits):
                kp[j] = hits[0][::-1]
        if np.isnan(kp).any():
            return []
        v = (kp[5] + kp[6]) / 2 - (kp[11] + kp[12]) / 2
        upright = -v[1] / (np.linalg.norm(v) + 1e-9)  # cos of angle to image-up
        conf = np.full(17, 0.95 if upright > 0.6 else 0.1)
        # When it is not confident it also gets the answer wrong.
        if upright <= 0.6:
            kp = kp + 25.0
        return [(kp, conf)]


@pytest.mark.parametrize("mode, expect_good", [("none", False), ("adaptive", True), ("all", True)])
def test_rotation_search_recovers_inverted_frames(mode, expect_good):
    hw = (480, 640)
    k, _, fps, _ = make_flare(T=40, turns=1.0, px=60.0, drift=(0, 0))
    k = np.round(k)
    frames = [_render(p, hw) for p in k]
    model = UprightOnlyModel()
    raw = extract_keypoints(frames, fps, model, rotation=mode, progress=False)
    err = np.abs(raw.kpts - k).max(axis=(1, 2))
    good = (err < 1.0) & (raw.conf.mean(1) > 0.5)
    if expect_good:
        assert good.all()
    else:
        assert good.mean() < 0.6
    if mode == "adaptive":
        assert model.calls < 2.5 * len(frames)  # much cheaper than "all"
