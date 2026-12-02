"""Turn a folder of long videos into a labelled flare-attempt dataset, no manual cropping.

    python -m flare_pose.harvest videos/*.mp4 -o data/
    python -m flare_pose.harvest data/raw/*.raw.npz --from-raw -o data/   # re-segment only

For each video:
  1. pose on every sampled frame  -> data/raw/<video>.raw.npz   (cached; skipped if present)
  2. find flare attempts + auto labels (segment.py)
  3. each attempt -> data/attempts/<video>__<n>.npz  with the (64,17,4) tensor
  4. a contact sheet per attempt (6 frames + skeleton) -> data/review/<video>__<n>.jpg
  5. one row per attempt in data/labels.csv, and data/review.html to check them by eye

To correct a label, fill `override` in labels.csv with `success` or `fail`
(and optionally `override_tags`, e.g. `hips_low;bent_legs`); training uses the
override when present. Re-running harvest keeps existing overrides.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .extract import RawPose
from .process import keypoints_to_tensor
from .faults import FAULTS, analyse_attempt, per_frame, resample_bool
from .segment import TAGS, LabelRules, SegmentRules, clean_track, find_attempts

FIELDS = ["id", "video", "source", "start_s", "end_s", "rotations", "hip_height", "knee_deg",
          "split", "auto_label", "auto_tags", "crash_s", "cause", "override", "override_tags", "override_cause", "reviewer"]


def load_labels(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def save_labels(path: Path, rows: dict):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for k in sorted(rows):
            w.writerow(rows[k])


def contact_sheet(video, raw: RawPose, start, end, out, n=6, src_step=1):
    """Grab n frames between sampled indices [start, end) and draw the skeleton."""
    import cv2

    from .skeleton import SKELETON_EDGES

    cap = cv2.VideoCapture(str(video))
    tiles = []
    for t in np.linspace(start, end - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * src_step))
        ok, f = cap.read()
        if not ok:
            continue
        H, W = f.shape[:2]
        hw = raw.frame_hw
        s = W / hw[1] if hw[1] else 1.0
        p, c = raw.kpts[t] * s, raw.conf[t]
        for a, b in SKELETON_EDGES:
            if c[a] > 0.3 and c[b] > 0.3 and np.isfinite(p[[a, b]]).all():
                cv2.line(f, tuple(p[a].astype(int)), tuple(p[b].astype(int)), (0, 255, 0), max(2, W // 300))
        f = cv2.resize(f, (320, int(320 * H / W)))
        cv2.putText(f, f"{t / raw.fps:.1f}s", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(f)
    cap.release()
    if tiles:
        h = min(t.shape[0] for t in tiles)
        cv2.imwrite(str(out), np.hstack([t[:h] for t in tiles]), [cv2.IMWRITE_JPEG_QUALITY, 80])


def write_review_html(out_dir: Path, rows: dict):
    items = []
    for k in sorted(rows):
        r = rows[k]
        img = f"review/{k}.jpg"
        lab = r.get("override") or r["auto_label"]
        color = "#2a7" if lab == "success" else "#c33"
        link = r["source"]
        if link.startswith("http") and "youtube" in link:
            link += f"&t={int(float(r['start_s']))}s"
        items.append(
            f'<div style="margin:8px 0"><b style="color:{color}">{k}: {lab}</b> '
            f'rot={r["rotations"]} hip={r["hip_height"]} knee={r["knee_deg"]} split={r["split"]} '
            f'tags=[{r["auto_tags"]}] crash={r.get("crash_s", "")}s cause={r.get("cause", "")} <a href="{link}">{r["start_s"]}-{r["end_s"]}s</a><br>'
            f'<img src="{img}" style="max-width:100%" loading="lazy"></div>')
    (out_dir / "review.html").write_text(
        "<html><body style='font-family:sans-serif'><h2>Auto-detected flare attempts</h2>"
        "<p>Fix wrong labels in labels.csv: <b>override</b> = success / fail / skip (not a flare); "
        "<b>override_cause</b> = the body part that made it crash, one of hips_low, left_leg_low, "
        "right_leg_low, left_knee_bent, right_knee_bent, legs_closed, arm_bent. "
        "Put who checked it in <b>reviewer</b> (e.g. your name, or claude). "
        "Attempts with override_cause are scored separately as checked blame.</p>" + "\n".join(items) + "</body></html>")


def video_source(video: Path) -> str:
    info = video.with_suffix(".info.json")
    if info.exists():
        try:
            return json.loads(info.read_text()).get("webpage_url", video.name)
        except Exception:
            pass
    return video.name


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("-o", "--out", default="data")
    ap.add_argument("--from-raw", action="store_true", help="inputs are *.raw.npz (no video)")
    ap.add_argument("--fps", type=float, default=15, help="pose sampling rate")
    ap.add_argument("--max-side", type=int, default=960)
    ap.add_argument("--mode", default="balanced")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--rotation", default="adaptive")
    ap.add_argument("--no-sheets", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out)
    for d in ("raw", "attempts", "review"):
        (out / d).mkdir(parents=True, exist_ok=True)
    labels_path = out / "labels.csv"
    rows = load_labels(labels_path)
    backend = None
    seg, lab = SegmentRules(), LabelRules()

    for inp in map(Path, args.inputs):
        if args.from_raw:
            name = inp.name.removesuffix(".raw.npz")
            raw, video, step, source = RawPose.load(inp), None, 1, name
        else:
            name = inp.stem
            cache = out / "raw" / f"{name}.raw.npz"
            from .stream import sample_step, video_info
            fps, _ = video_info(inp)
            step = sample_step(fps, args.fps)
            if cache.exists():
                raw = RawPose.load(cache)
            else:
                if backend is None:
                    from .extract import make_backend
                    backend = make_backend("rtmlib", mode=args.mode, device=args.device)
                from .stream import extract_video
                try:
                    raw = extract_video(inp, backend, args.fps, args.max_side, args.rotation)
                except Exception as e:  # unreadable file etc.
                    print(f"[skip] {inp}: {e}")
                    continue
                raw.save(cache)
            video, source = inp, video_source(inp)
        if len(raw.kpts) < 10:
            print(f"[skip] {inp}: too short")
            continue

        attempts, _ = find_attempts(raw.kpts, raw.conf, raw.fps, seg, lab)
        fcache = per_frame(clean_track(raw.kpts, raw.conf), raw.fps) if attempts else None
        # drop stale rows of this video, keeping overrides by id
        old = {k: v for k, v in rows.items() if v["video"] == name}
        for k in old:
            rows.pop(k)
        for i, a in enumerate(attempts):
            aid = f"{name}__{i:03d}"
            try:
                res = keypoints_to_tensor(raw.kpts[a.start:a.end], raw.conf[a.start:a.end], raw.fps)
            except ValueError as e:
                print(f"  [fail] {aid}: {e}")
                continue
            fr = analyse_attempt(raw.kpts, raw.conf, raw.fps, a.start, a.end, a.success, cache=fcache,
                                 core=(a.core_start, a.core_end))
            np.savez_compressed(out / "attempts" / f"{aid}.npz", tensor=res["tensor"], conf=res["conf"],
                                visible=res["visible"], torso_angle=res["torso_angle"],
                                fps=raw.fps, success=a.success,
                                tags=np.array([t in a.tags for t in TAGS]),
                                frame_faults=resample_bool(fr.active, len(res["tensor"])))
            r = {"id": aid, "video": name, "source": source, "start_s": f"{a.start_s:.2f}",
                 "end_s": f"{a.end_s:.2f}", "rotations": a.rotations,
                 "hip_height": f"{a.hip_height:.2f}", "knee_deg": f"{a.knee_deg:.0f}",
                 "split": f"{a.split:.2f}", "auto_label": "success" if a.success else "fail",
                 "auto_tags": ";".join(a.tags), "override": "", "override_tags": "",
                 "crash_s": "" if fr.crash is None else f"{fr.crash / raw.fps:.2f}",
                 "cause": fr.cause or ""}
            if aid in old:
                for col in ("override", "override_tags", "override_cause", "reviewer"):
                    r[col] = old[aid].get(col, "")
            rows[aid] = r
            if video is not None and not args.no_sheets:
                contact_sheet(video, raw, a.start, a.end, out / "review" / f"{aid}.jpg", src_step=step)
        ns = sum(a.success for a in attempts)
        print(f"[ok] {inp}: {len(raw.kpts) / raw.fps:.0f}s, {len(attempts)} attempts "
              f"({ns} success, {len(attempts) - ns} fail)")
        save_labels(labels_path, rows)

    save_labels(labels_path, rows)
    write_review_html(out, rows)
    n = len(rows)
    ns = sum((r.get("override") or r["auto_label"]) == "success" for r in rows.values())
    print(f"dataset: {n} attempts, {ns} success, {n - ns} fail -> {labels_path}")


if __name__ == "__main__":
    main()
