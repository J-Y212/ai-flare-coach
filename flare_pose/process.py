"""Turn raw per-frame keypoints into a fixed-size (64, 17, 4) tensor.

Pure numpy, no model needed, so it can be unit tested and re-run on cached
raw keypoints while you experiment with normalization choices.

Feature layout of the output tensor, last axis: (x, y, vx, vy)
  * x, y   : body-centered, scaled so the torso length is 1, y points UP.
  * vx, vy : time derivative of x, y (torso lengths per second by default).
"""
from __future__ import annotations

import numpy as np

from .skeleton import L_HIP, L_SHO, NUM_KEYPOINTS, R_HIP, R_SHO, SWAP_GROUPS


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _nanmid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Midpoint of two (..., 2) arrays; falls back to whichever one is present."""
    out = (a + b) / 2.0
    out = np.where(np.isnan(out), np.where(np.isnan(a), b, a), out)
    return out


def body_axes(kpts: np.ndarray):
    """Return (mid_hip, mid_shoulder) for (T, 17, 2) keypoints (NaN = missing)."""
    mid_hip = _nanmid(kpts[:, L_HIP], kpts[:, R_HIP])
    mid_sho = _nanmid(kpts[:, L_SHO], kpts[:, R_SHO])
    return mid_hip, mid_sho


def torso_angle(kpts: np.ndarray, y_up: bool = False) -> np.ndarray:
    """Angle (radians) of the hip->shoulder vector per frame.

    With image coordinates (y down) an upright person gives -pi/2; with y_up an
    upright person gives +pi/2 and a fully inverted one gives -pi/2.
    """
    mid_hip, mid_sho = body_axes(kpts)
    v = mid_sho - mid_hip
    return np.arctan2(v[:, 1], v[:, 0])


# ----------------------------------------------------------------------------
# 1. left/right swap correction
# ----------------------------------------------------------------------------
def fix_left_right_swaps(kpts: np.ndarray, conf: np.ndarray, ratio: float = 0.7):
    """Undo per-frame left/right label flips using temporal consistency.

    Pose estimators trained mostly on upright people often swap left and right
    limbs when the body is inverted or seen from behind, which is constant in
    flares. For each limb group (face, arms, legs) we compare frame t with the
    last corrected frame: if swapping the group's labels makes it fit
    noticeably better (cost < ratio * current cost), we swap it.

    kpts: (T, 17, 2) with NaN for missing joints. conf: (T, 17).
    Returns corrected copies and a (T, n_groups) bool array of swaps made.
    """
    kpts = kpts.copy()
    conf = conf.copy()
    T = kpts.shape[0]
    group_names = list(SWAP_GROUPS)
    swapped = np.zeros((T, len(group_names)), dtype=bool)
    ref = kpts[0].copy()  # last known position of every joint

    for t in range(T):
        if t > 0:
            for g, name in enumerate(group_names):
                pairs = SWAP_GROUPS[name]
                left = [l for l, _ in pairs]
                right = [r for _, r in pairs]
                cur_l, cur_r = kpts[t, left], kpts[t, right]
                ref_l, ref_r = ref[left], ref[right]
                keep = np.concatenate([np.linalg.norm(cur_l - ref_l, axis=-1),
                                       np.linalg.norm(cur_r - ref_r, axis=-1)])
                swap = np.concatenate([np.linalg.norm(cur_r - ref_l, axis=-1),
                                       np.linalg.norm(cur_l - ref_r, axis=-1)])
                ok = ~np.isnan(keep) & ~np.isnan(swap)
                if ok.sum() < 2:
                    continue
                if swap[ok].sum() < ratio * keep[ok].sum():
                    kpts[t, left], kpts[t, right] = cur_r.copy(), cur_l.copy()
                    conf[t, left], conf[t, right] = conf[t, right].copy(), conf[t, left].copy()
                    swapped[t, g] = True
        seen = ~np.isnan(kpts[t, :, 0])
        ref[seen] = kpts[t, seen]
    return kpts, conf, swapped


# ----------------------------------------------------------------------------
# 2. gap filling, smoothing, resampling
# ----------------------------------------------------------------------------
def interpolate_missing(kpts: np.ndarray):
    """Linearly fill NaN gaps along time per joint; hold values at the ends.

    Returns (filled, never_seen) where never_seen is a (17,) bool mask of joints
    that were missing in every frame (they are filled with NaN for now).
    """
    T = kpts.shape[0]
    out = kpts.copy()
    t = np.arange(T)
    never_seen = np.zeros(kpts.shape[1], dtype=bool)
    for j in range(kpts.shape[1]):
        good = ~np.isnan(kpts[:, j, 0])
        if not good.any():
            never_seen[j] = True
            continue
        for c in range(2):
            out[:, j, c] = np.interp(t, t[good], kpts[good, j, c])
    return out, never_seen


def gaussian_smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian filter along axis 0 with edge padding. sigma in frames."""
    if sigma <= 0 or x.shape[0] < 3:
        return x
    radius = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(x, [(radius, radius)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    flat = pad.reshape(pad.shape[0], -1)
    out = np.stack([np.convolve(flat[:, i], k, mode="valid") for i in range(flat.shape[1])], axis=1)
    return out.reshape(x.shape)


def resample(x: np.ndarray, n: int) -> np.ndarray:
    """Linearly resample array (T, ...) to (n, ...) over the same time span."""
    T = x.shape[0]
    if T == 1:
        return np.repeat(x, n, axis=0)
    src = np.arange(T)
    dst = np.linspace(0, T - 1, n)
    flat = x.reshape(T, -1)
    out = np.stack([np.interp(dst, src, flat[:, i]) for i in range(flat.shape[1])], axis=1)
    return out.reshape((n,) + x.shape[1:])


# ----------------------------------------------------------------------------
# 3. normalization
# ----------------------------------------------------------------------------
def normalize(kpts: np.ndarray, center: str = "frame", scale_percentile: float = 90.0,
              align: str = "none"):
    """Center, scale and (optionally) rotate keypoints. Input (T, 17, 2), no NaN in torso.

    center: "frame" subtracts each frame's mid-hip (removes travel across the floor,
            keeps limbs relative to the pelvis); "clip" subtracts the clip-mean
            mid-hip (keeps the pelvis trajectory, e.g. hip rising/dropping).
    scale:  divide by a high percentile of the hip->shoulder distance over the clip.
            Torso length is rotation invariant, so inverted frames scale the same
            as upright ones; the percentile ignores frames where the torso is
            foreshortened.
    align:  "none" keeps the true orientation (recommended: whether the body is
            inverted is part of the move). "torso" rotates every frame so the
            torso points up, which removes the spin and leaves only body shape.
    Also flips y so that +y is up.
    """
    k = kpts.copy()
    k[..., 1] *= -1.0  # image y-down -> y-up
    mid_hip, mid_sho = body_axes(k)

    if center == "frame":
        k = k - mid_hip[:, None, :]
    elif center == "clip":
        k = k - np.nanmean(mid_hip, axis=0)[None, None, :]
    else:
        raise ValueError(f"unknown center mode {center!r}")

    torso_len = np.linalg.norm(mid_sho - mid_hip, axis=-1)
    s = np.nanpercentile(torso_len, scale_percentile) if np.isfinite(torso_len).any() else np.nan
    if not np.isfinite(s) or s <= 1e-6:
        # Fall back to the spread of all joints if the torso is unusable.
        s = float(np.nanmedian(np.nanstd(k, axis=1).sum(-1))) or 1.0
    k = k / s

    v = mid_sho - mid_hip
    angle = np.arctan2(v[:, 1], v[:, 0])  # y-up angle, +pi/2 = upright
    if align == "torso":
        rot = np.pi / 2 - angle  # rotate so torso points to +y
        c, si = np.cos(rot), np.sin(rot)
        R = np.stack([np.stack([c, -si], -1), np.stack([si, c], -1)], -2)  # (T,2,2)
        if center == "clip":
            # rotate about each frame's pelvis so the rotation does not move it
            piv = ((mid_hip - np.nanmean(mid_hip, axis=0)) / s)[:, None, :]
            k = np.einsum("tij,tkj->tki", R, k - piv) + piv
        else:
            k = np.einsum("tij,tkj->tki", R, k)
    elif align != "none":
        raise ValueError(f"unknown align mode {align!r}")
    return k, float(s), angle


# ----------------------------------------------------------------------------
# full pipeline
# ----------------------------------------------------------------------------
def keypoints_to_tensor(
    kpts: np.ndarray,
    conf: np.ndarray,
    fps: float,
    n_frames: int = 64,
    conf_thr: float = 0.3,
    fix_swaps: bool = True,
    smooth_sigma: float = 1.0,
    center: str = "frame",
    align: str = "none",
    velocity_units: str = "second",
) -> dict:
    """Raw keypoints -> dict with the (n_frames, 17, 4) tensor plus side info.

    kpts: (T, 17, 2) pixel coordinates (NaN allowed). conf: (T, 17) in [0, 1].
    Returns dict(tensor, conf, visible, torso_angle, scale, swaps).
      tensor      (n_frames, 17, 4) float32  x, y, vx, vy
      conf        (n_frames, 17)  resampled detector confidence (0 for filled gaps)
      visible     (n_frames, 17)  bool, True where the joint was actually detected
                                  near that time (False = interpolated / never seen)
      torso_angle (n_frames,)     radians, y-up; +pi/2 upright, -pi/2 inverted
    """
    kpts = np.asarray(kpts, dtype=np.float64)
    conf = np.asarray(conf, dtype=np.float64)
    if kpts.ndim != 3 or kpts.shape[1:] != (NUM_KEYPOINTS, 2):
        raise ValueError(f"expected (T, 17, 2) keypoints, got {kpts.shape}")
    T = kpts.shape[0]
    if T == 0:
        raise ValueError("no frames")

    k = kpts.copy()
    low = (conf < conf_thr) | np.isnan(conf)
    k[low] = np.nan
    c = np.where(low, 0.0, conf)

    swaps = np.zeros((T, len(SWAP_GROUPS)), dtype=bool)
    if fix_swaps:
        k, c, swaps = fix_left_right_swaps(k, c)

    visible = ~np.isnan(k[..., 0])
    k, never_seen = interpolate_missing(k)
    if never_seen[[L_HIP, R_HIP, L_SHO, R_SHO]].all():
        raise ValueError("torso (hips/shoulders) never detected; cannot normalize")

    k, scale, angle = normalize(k, center=center, align=align)
    k[:, never_seen] = 0.0
    k = gaussian_smooth(k, smooth_sigma)

    # resample positions (and side channels) to the fixed length
    k64 = resample(k, n_frames)
    c64 = resample(c, n_frames)
    vis64 = resample(visible.astype(np.float64), n_frames) > 0.5
    # unwrap before resampling so a spin through +-pi interpolates correctly
    ang64 = np.angle(np.exp(1j * resample(np.unwrap(angle), n_frames)))

    # velocities by central differences on the resampled timeline
    if velocity_units == "second":
        duration = (T - 1) / fps if T > 1 else 1.0
        dt = duration / (n_frames - 1)
    elif velocity_units == "frame":
        dt = 1.0  # per resampled frame: duration-invariant, drops tempo information
    else:
        raise ValueError(f"unknown velocity_units {velocity_units!r}")
    vel = np.gradient(k64, dt, axis=0) if n_frames > 1 else np.zeros_like(k64)

    tensor = np.concatenate([k64, vel], axis=-1).astype(np.float32)
    return dict(
        tensor=tensor,
        conf=c64.astype(np.float32),
        visible=vis64,
        torso_angle=ang64.astype(np.float32),
        scale=scale,
        swaps=swaps,
    )

