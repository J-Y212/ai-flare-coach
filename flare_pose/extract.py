"""Run an off-the-shelf COCO-17 pose estimator over a video.

Two backends are supported, both downloading pretrained weights on first use:
  * "rtmlib"      : YOLOX person detector + RTMPose (ONNX Runtime, no PyTorch).
  * "ultralytics" : YOLO11-pose (needs PyTorch).

Flares spin the dancer through every orientation, and most pose models were
trained on mostly-upright people, so this module can run the model on the frame
rotated by 0/90/180/270 degrees and keep the most confident answer (see
`rotation` in `extract_keypoints`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .skeleton import L_HIP, L_SHO, NUM_KEYPOINTS, R_HIP, R_SHO


# ----------------------------------------------------------------------------
# backends: frame (H, W, 3 BGR) -> list of (kpts (17, 2), scores (17,))
# ----------------------------------------------------------------------------
class RTMLibBackend:
    def __init__(self, mode: str = "balanced", device: str = "cpu"):
        from rtmlib import Body

        self.model = Body(mode=mode, backend="onnxruntime", device=device, to_openpose=False)

    def __call__(self, frame):
        kpts, scores = self.model(frame)
        kpts = np.asarray(kpts, dtype=np.float64).reshape(-1, NUM_KEYPOINTS, 2)
        scores = np.asarray(scores, dtype=np.float64).reshape(-1, NUM_KEYPOINTS)
        # RTMPose SimCC scores can slightly exceed 1; clip so thresholds behave
        # the same as for heatmap models.
        scores = np.clip(scores, 0.0, 1.0)
        return list(zip(kpts, scores))


class UltralyticsBackend:
    def __init__(self, weights: str = "yolo11m-pose.pt", device: str | None = None):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.device = device

    def __call__(self, frame):
        r = self.model(frame, verbose=False, device=self.device)[0]
        if r.keypoints is None or len(r.keypoints) == 0:
            return []
        xy = r.keypoints.xy.cpu().numpy().astype(np.float64)
        sc = r.keypoints.conf
        sc = np.ones(xy.shape[:2]) if sc is None else sc.cpu().numpy().astype(np.float64)
        return list(zip(xy, sc))


def make_backend(name: str, **kw):
    if name == "rtmlib":
        return RTMLibBackend(**kw)
    if name == "ultralytics":
        return UltralyticsBackend(**kw)
    raise ValueError(f"unknown backend {name!r}")


# ----------------------------------------------------------------------------
# exact 90-degree rotations of images and points
# ----------------------------------------------------------------------------
def rotate_frame(frame: np.ndarray, k: int) -> np.ndarray:
    """Rotate by k*90 degrees counter-clockwise (lossless)."""
    return np.ascontiguousarray(np.rot90(frame, k % 4))


def unrotate_points(pts: np.ndarray, k: int, orig_hw: tuple[int, int]) -> np.ndarray:
    """Map (..., 2) pixel coords in an image produced by rotate_frame(img, k)
    back to coordinates in the original image of size orig_hw = (H, W)."""
    k %= 4
    H, W = orig_hw
    x, y = pts[..., 0], pts[..., 1]
    if k == 0:
        ox, oy = x, y
    elif k == 1:   # CCW 90: new(x', y') = (y, W-1-x)
        ox, oy = W - 1 - y, x
    elif k == 2:
        ox, oy = W - 1 - x, H - 1 - y
    else:          # CW 90:  new(x', y') = (H-1-y, x)
        ox, oy = y, H - 1 - x
    return np.stack([ox, oy], axis=-1)


# ----------------------------------------------------------------------------
# person selection / tracking
# ----------------------------------------------------------------------------
def _bbox(kpts, scores, thr):
    m = scores >= thr
    if m.sum() < 2:
        m = np.ones_like(m)
    p = kpts[m]
    return np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()])


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def select_person(people, prev_box, thr=0.3):
    """Pick the dancer: best overlap with last frame's box, else the biggest
    confident person. Returns (kpts, scores, box) or None."""
    if not people:
        return None
    best, best_val = None, -np.inf
    for kp, sc in people:
        box = _bbox(kp, sc, thr)
        area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
        val = float(np.mean(sc)) * np.sqrt(area)
        if prev_box is not None:
            val = _iou(box, prev_box) * 10.0 + float(np.mean(sc)) + 1e-6 * np.sqrt(area)
        if val > best_val:
            best, best_val = (kp, sc, box), val
    return best


def _upright_k(kpts, scores, thr=0.3):
    """Rotation (k*90 CCW) that would make this pose roughly upright, or None."""
    if scores[[L_SHO, R_SHO, L_HIP, R_HIP]].min() < thr:
        return None
    sho = (kpts[L_SHO] + kpts[R_SHO]) / 2
    hip = (kpts[L_HIP] + kpts[R_HIP]) / 2
    v = sho - hip
    ang = np.degrees(np.arctan2(-v[1], v[0]))  # y-up angle; 90 = upright
    # rotating the image CCW by k*90 adds k*90 to this angle; want ~90
    return int(np.round((90 - ang) / 90.0)) % 4


# ----------------------------------------------------------------------------
# main entry
# ----------------------------------------------------------------------------
@dataclass
class RawPose:
    kpts: np.ndarray       # (T, 17, 2) pixel coords in the original frame, NaN if no person
    conf: np.ndarray       # (T, 17)
    fps: float
    frame_hw: tuple
    rotation_k: np.ndarray  # (T,) which k*90 rotation produced each frame's pose (-1 = none)

    def save(self, path):
        np.savez_compressed(path, kpts=self.kpts, conf=self.conf, fps=self.fps,
                            frame_hw=np.array(self.frame_hw), rotation_k=self.rotation_k)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(d["kpts"], d["conf"], float(d["fps"]), tuple(d["frame_hw"]), d["rotation_k"])


def read_video(path, start_s=None, end_s=None):
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = i / fps
        i += 1
        if start_s is not None and t < start_s:
            continue
        if end_s is not None and t > end_s:
            break
        frames.append(f)
    cap.release()
    return frames, fps


def extract_keypoints(frames, fps, backend, rotation: str = "adaptive",
                      min_score: float = 0.5, thr: float = 0.3, progress: bool = True) -> RawPose:
    """Run `backend` over frames and track the main dancer.

    rotation:
      "none"     - run once on the upright frame (fastest).
      "adaptive" - run on the upright frame and on the rotation that would make
                   the previous frame's body upright; if the best mean keypoint
                   score is still below `min_score`, try the remaining rotations.
                   Typically 1-2x the cost of "none".
      "all"      - always run all four rotations and keep the most confident (4x cost).
    """
    T = len(frames)
    it = frames
    if progress:
        try:
            from tqdm import tqdm
            it = tqdm(frames, desc="pose", unit="frame")
        except ImportError:
            pass
    tracker = Tracker(backend, rotation, min_score, thr)
    out = [tracker.step(f) for f in it]
    kpts = np.full((T, NUM_KEYPOINTS, 2), np.nan)
    conf = np.zeros((T, NUM_KEYPOINTS))
    rot_used = np.full(T, -1, dtype=int)
    for t, r in enumerate(out):
        if r is not None:
            kpts[t], conf[t], rot_used[t] = r
    return RawPose(kpts, conf, float(fps), tuple(frames[0].shape[:2]) if T else (0, 0), rot_used)


class Tracker:
    """Frame-by-frame pose + rotation search + dancer tracking (keeps state)."""

    def __init__(self, backend, rotation="adaptive", min_score=0.5, thr=0.3):
        if rotation not in ("none", "adaptive", "all"):
            raise ValueError(f"unknown rotation mode {rotation!r}")
        self.backend, self.rotation, self.min_score, self.thr = backend, rotation, min_score, thr
        self.prev_box, self.prev_k = None, 0

    def step(self, f):
        """Returns (kpts (17,2), scores (17,), rotation k) or None."""
        hw = f.shape[:2]
        if self.rotation == "none":
            order = [0]
        elif self.rotation == "all":
            order = [0, 1, 2, 3]
        else:
            order = list(dict.fromkeys([self.prev_k, 0]))

        best = None
        tried = set()
        while True:
            for k in order:
                if k in tried:
                    continue
                tried.add(k)
                people = self.backend(rotate_frame(f, k))
                people = [(unrotate_points(kp, k, hw), sc) for kp, sc in people]
                sel = select_person(people, self.prev_box, self.thr)
                if sel is not None and (best is None or sel[1].mean() > best[1][1].mean()):
                    best = (k, sel)
            if self.rotation != "adaptive" or len(tried) == 4 or (best and best[1][1].mean() >= self.min_score):
                break
            order = [k for k in range(4) if k not in tried]

        if best is None:
            return None
        k, (kp, sc, box) = best
        self.prev_box = box
        # Remember which rotation would show this body upright for the next frame.
        uk = _upright_k(kp, sc, self.thr)
        if uk is not None:
            self.prev_k = uk
        return kp, sc, k
