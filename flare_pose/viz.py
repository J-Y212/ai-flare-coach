"""Debug overlays: draw the tracked skeleton on the video, and plot the tensor."""
from __future__ import annotations

import numpy as np

from .skeleton import SKELETON_EDGES


def _side(a, b):
    """'L' if both joints are left-side (odd COCO index), 'R' if both right, else 'C'."""
    if a % 2 == 1 and b % 2 == 1:
        return "L"
    if a and b and a % 2 == 0 and b % 2 == 0:
        return "R"
    return "C"


def write_overlay(frames, kpts, conf, out_path, fps, thr=0.3, rotation_k=None):
    import cv2

    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for t, f in enumerate(frames):
        img = f.copy()
        kp, sc = kpts[t], conf[t]
        for a, b in SKELETON_EDGES:
            if sc[a] >= thr and sc[b] >= thr and not np.isnan(kp[[a, b]]).any():
                # left side blue, right side orange, centre green (BGR)
                col = {"L": (255, 128, 0), "R": (0, 128, 255), "C": (0, 255, 0)}[_side(a, b)]
                cv2.line(img, tuple(map(int, kp[a])), tuple(map(int, kp[b])), col, 2)
        for j in range(kp.shape[0]):
            if sc[j] >= thr and not np.isnan(kp[j]).any():
                cv2.circle(img, tuple(map(int, kp[j])), 3, (255, 255, 255), -1)
        if rotation_k is not None:
            cv2.putText(img, f"rot {int(rotation_k[t]) * 90 if rotation_k[t] >= 0 else '-'}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        vw.write(img)
    vw.release()


def plot_tensor(tensor, out_path, step=8):
    """Stick figures of every `step`-th normalized frame, side by side."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    idx = list(range(0, tensor.shape[0], step))
    fig, axes = plt.subplots(1, len(idx), figsize=(2 * len(idx), 2.4))
    for ax, t in zip(np.atleast_1d(axes), idx):
        p = tensor[t, :, :2]
        for a, b in SKELETON_EDGES:
            ax.plot(p[[a, b], 0], p[[a, b], 1], "-", lw=1.5,
                    color={"L": "tab:blue", "R": "tab:orange", "C": "gray"}[_side(a, b)])
        ax.scatter(p[:, 0], p[:, 1], s=6, c="k")
        ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect("equal")
        ax.set_title(f"t={t}", fontsize=8); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
