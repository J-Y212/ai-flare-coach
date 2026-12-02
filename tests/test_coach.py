"""coach.py on synthetic tracks: upload fallback and the text report (no pose model)."""
import numpy as np

from flare_pose.coach import coach, find_attempts_for_upload, format_report
from flare_pose.extract import RawPose
from tests.test_segment import standing, track


def _raw(k, c, fps):
    return RawPose(k, c, fps, (480, 640), np.zeros(len(k), int))


def test_strict_detection_used_for_a_clear_flare():
    k, c, fps, _ = track(n_cycles=3)
    att, how = find_attempts_for_upload(_raw(k, c, fps))
    assert how == "strict" and len(att) == 1


def test_upload_always_gets_coached():
    # nothing flare-like for the strict rules: the upload is still coached as one attempt
    k = np.array([standing() for _ in range(90)]) + np.random.default_rng(0).normal(0, 1, (90, 17, 2))
    raw = _raw(k, np.full(k.shape[:2], 0.9), 30.0)
    att, how = find_attempts_for_upload(raw)
    assert how in ("relaxed", "whole") and len(att) == 1
    rep, _, _ = coach(raw)
    text = format_report(rep)
    assert "Attempt 1" in text and "rough read" in text


def test_report_text_ranks_and_handles_empty():
    k, c, fps, _ = track(n_cycles=1.2, hip_h=0.7)
    rep, _, _ = coach(_raw(k, c, fps))
    text = format_report(rep)
    assert "DID NOT LAND" in text and "What ended it" in text and "Main fix" in text
    assert "couldn't see the dancer" in format_report([])
