"""Pose extraction for long videos without loading every frame into memory.

`extract_keypoints` in extract.py takes a list of frames, which is fine for a
trimmed 3 s clip but not for a 10 minute tutorial. This streams the video,
samples it down to `target_fps`, shrinks big frames to `max_side` pixels (the
pose model works at ~640 px anyway) and runs the same rotation search and
person tracking frame by frame.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .extract import RawPose, Tracker


def video_info(path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return fps, n


def iter_frames(path, step=1, max_side=960):
    """Yield (source_frame_index, BGR frame) for every `step`-th frame."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video {path}")
    i = 0
    while cap.grab():
        if i % step == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            h, w = f.shape[:2]
            s = max_side / max(h, w) if max_side else 1.0
            if s < 1.0:
                f = cv2.resize(f, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            yield i, f
        i += 1
    cap.release()


def sample_step(fps, target_fps):
    return max(1, int(round(fps / target_fps))) if target_fps else 1


def extract_video(path, backend, target_fps=15, max_side=960, rotation="adaptive",
                  thr=0.3, progress=True) -> RawPose:
    """Whole-video RawPose at the sampled frame rate.

    Keypoints are in the resized frame's pixels and `frame_hw` is the resized
    size. The returned fps is the sampled rate, so (index / fps) is seconds.
    """
    path = Path(path)
    fps, n = video_info(path)
    step = sample_step(fps, target_fps)
    tracker = Tracker(backend, rotation, thr=thr)
    kp, cf, rk, hw = [], [], [], (0, 0)
    it = iter_frames(path, step, max_side)
    if progress:
        try:
            from tqdm import tqdm
            it = tqdm(it, total=(n + step - 1) // step if n else None, desc=f"pose {path.name}",
                      unit="f")
        except ImportError:
            pass
    for _, f in it:
        hw = f.shape[:2]
        r = tracker.step(f)
        if r is None:
            kp.append(np.full((17, 2), np.nan)), cf.append(np.zeros(17)), rk.append(-1)
        else:
            kp.append(r[0]), cf.append(r[1]), rk.append(r[2])
    if not kp:
        return RawPose(np.zeros((0, 17, 2)), np.zeros((0, 17)), fps / step, hw, np.zeros(0, int))
    return RawPose(np.array(kp), np.array(cf), fps / step, hw, np.array(rk))
