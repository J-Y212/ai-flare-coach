"""The flare coach model: a small temporal CNN over the (64, 17, 4) pose tensor.

Input per time step: x, y, vx, vy for 17 joints plus their confidence -> 85
channels. Output: one logit for "success" and one per mistake tag (segment.TAGS), plus
per-time-step logits for each body-part fault (faults.FAULTS), which is what
lets the coach say *when* and *where* the attempt went wrong.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .faults import FAULTS, GROUPS
from .segment import TAGS
from .skeleton import FLIP_PERM

N_IN = 17 * 5


def features(tensor: np.ndarray, conf: np.ndarray) -> np.ndarray:
    """(T,17,4) + (T,17) -> (85, T) float32, channels first."""
    vel_scale = 0.1  # velocities are ~10x larger than positions (torso lengths / s)
    t = tensor.astype(np.float32).copy()
    t[..., 2:] *= vel_scale
    x = np.concatenate([t, conf[..., None].astype(np.float32)], axis=-1)  # (T,17,5)
    return x.reshape(x.shape[0], -1).T.copy()


def augment(tensor: np.ndarray, conf: np.ndarray, rng: np.random.Generator, return_flip=False):
    """Random horizontal flip, small rotation, scale and time shift.

    Clip labels are unchanged. With return_flip=True also returns (flipped, shift)
    so per-frame left/right labels can be mirrored and shifted to match.
    """
    t, c = tensor.copy(), conf.copy()
    flipped = rng.random() < 0.5
    if flipped:
        t = t[:, FLIP_PERM]
        c = c[:, FLIP_PERM]
        t[..., [0, 2]] *= -1
    a = rng.normal(0, np.radians(10))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    t[..., :2] = t[..., :2] @ R.T
    t[..., 2:] = t[..., 2:] @ R.T
    t *= rng.uniform(0.9, 1.1)
    sh = rng.integers(-4, 5)
    t, c = np.roll(t, sh, 0), np.roll(c, sh, 0)
    t += rng.normal(0, 0.02, t.shape).astype(np.float32)
    if return_flip:
        return t, c, flipped, int(sh)
    return t, c


class FlareCoachNet(nn.Module):
    def __init__(self, n_in=N_IN, width=64, n_tags=len(TAGS), n_faults=len(FAULTS), dropout=0.3):
        super().__init__()

        def block(i, o, d):
            return nn.Sequential(nn.Conv1d(i, o, 5, padding=2 * d, dilation=d), nn.BatchNorm1d(o),
                                 nn.GELU(), nn.Dropout(dropout))

        self.net = nn.Sequential(block(n_in, width, 1), block(width, width, 2),
                                 block(width, width, 4), block(width, width, 8))
        self.head = nn.Linear(2 * width, 1 + n_tags)
        self.frame_head = nn.Conv1d(width, n_faults, 1)
        # which body part caused the crash (softmax over faults.GROUPS), for failed attempts;
        # the side (left/right) is then taken from the per-frame measurements
        self.cause_attn = nn.Conv1d(width, 1, 1)
        self.cause_head = nn.Sequential(nn.Linear(4 * width, width), nn.GELU(), nn.Dropout(dropout),
                                        nn.Linear(width, len(GROUPS)))

    def forward_all(self, x, return_cause=False):  # x: (B, 85, T)
        h = self.net(x)
        g = torch.cat([h.mean(-1), h.amax(-1)], -1)
        clip = self.head(g)                                         # (B, 1 + n_tags)
        frame = self.frame_head(h).transpose(1, 2)                  # (B, T, n_faults)
        if not return_cause:
            return clip, frame
        # attention pooling lets the head focus on the moments around the crash
        a = torch.softmax(self.cause_attn(h), dim=-1)               # (B, 1, T)
        focus = (h * a).sum(-1)                                     # (B, width)
        cause = self.cause_head(torch.cat([g, focus, (h * a).amax(-1)], -1))
        return clip, frame, cause

    def forward(self, x):
        return self.forward_all(x)[0]
