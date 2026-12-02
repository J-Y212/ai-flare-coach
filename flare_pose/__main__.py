"""CLI:  python -m flare_pose VIDEO [VIDEO ...] -o OUT_DIR

For each video writes OUT_DIR/<name>.npz with
  tensor (64, 17, 4), conf, visible, torso_angle, scale, fps
and OUT_DIR/<name>.raw.npz with the raw per-frame keypoints, so you can re-run
the normalization with different settings (--from-raw) without the pose model.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .extract import RawPose, extract_keypoints, make_backend, read_video
from .process import keypoints_to_tensor


def main(argv=None):
    ap = argparse.ArgumentParser(prog="flare_pose", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="video files, or *.raw.npz with --from-raw")
    ap.add_argument("-o", "--out", default="out", help="output directory")
    ap.add_argument("--from-raw", action="store_true", help="inputs are cached *.raw.npz files")
    ap.add_argument("--backend", default="rtmlib", choices=["rtmlib", "ultralytics"])
    ap.add_argument("--mode", default="balanced", help="rtmlib: lightweight|balanced|performance")
    ap.add_argument("--weights", default="yolo11m-pose.pt", help="ultralytics weights")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--rotation", default="adaptive", choices=["none", "adaptive", "all"])
    ap.add_argument("--start", type=float, help="trim: start time in seconds")
    ap.add_argument("--end", type=float, help="trim: end time in seconds")
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--conf-thr", type=float, default=0.3)
    ap.add_argument("--smooth", type=float, default=1.0, help="temporal gaussian sigma in frames (0 = off)")
    ap.add_argument("--center", default="frame", choices=["frame", "clip"])
    ap.add_argument("--align", default="none", choices=["none", "torso"])
    ap.add_argument("--velocity-units", default="second", choices=["second", "frame"])
    ap.add_argument("--no-swap-fix", action="store_true")
    ap.add_argument("--overlay", action="store_true", help="also write <name>.overlay.mp4")
    ap.add_argument("--plot", action="store_true", help="also write <name>.png of the normalized poses")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    backend = None

    for inp in map(Path, args.inputs):
        name = inp.name.removesuffix(".raw.npz") if args.from_raw else inp.stem
        frames = None
        if args.from_raw:
            raw = RawPose.load(inp)
        else:
            if backend is None:
                kw = {"mode": args.mode, "device": args.device} if args.backend == "rtmlib" \
                    else {"weights": args.weights, "device": args.device}
                backend = make_backend(args.backend, **kw)
            frames, fps = read_video(inp, args.start, args.end)
            if not frames:
                print(f"[skip] {inp}: no frames")
                continue
            raw = extract_keypoints(frames, fps, backend, rotation=args.rotation, thr=args.conf_thr)
            raw.save(out / f"{name}.raw.npz")

        try:
            res = keypoints_to_tensor(
                raw.kpts, raw.conf, raw.fps, n_frames=args.frames, conf_thr=args.conf_thr,
                fix_swaps=not args.no_swap_fix, smooth_sigma=args.smooth, center=args.center,
                align=args.align, velocity_units=args.velocity_units)
        except ValueError as e:
            print(f"[fail] {inp}: {e}")
            continue
        np.savez_compressed(out / f"{name}.npz", tensor=res["tensor"], conf=res["conf"],
                            visible=res["visible"], torso_angle=res["torso_angle"],
                            scale=res["scale"], fps=raw.fps)
        detected = np.isfinite(raw.kpts[:, 0, 0]).mean()
        print(f"[ok] {inp} -> {out / (name + '.npz')}  tensor {res['tensor'].shape}  "
              f"frames with a person {detected:.0%}  "
              f"L/R swaps fixed {int(res['swaps'].sum())}")

        if args.overlay and frames is not None:
            from .viz import write_overlay
            write_overlay(frames, raw.kpts, raw.conf, out / f"{name}.overlay.mp4", raw.fps,
                          args.conf_thr, raw.rotation_k)
        if args.plot:
            from .viz import plot_tensor
            plot_tensor(res["tensor"], out / f"{name}.png")


if __name__ == "__main__":
    main()
