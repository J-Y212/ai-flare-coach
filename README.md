# AI flare coach (CS230)

Watches a video of someone doing flares, finds every attempt automatically,
says whether it worked and what to fix (hips low, bent legs, legs closed, too
few circles). Pipeline:

```
YouTube videos ─► pose on every frame (RTMPose, rotation search) ─► find flare attempts
  ─► auto-label success/fail + mistakes ─► (64,17,4) tensors ─► temporal CNN coach
```

## Use it: upload a flare, get coached

```bash
pip install -r requirements.txt
python -m flare_pose.app            # web app at http://127.0.0.1:7860 (upload -> coached video + tips)
python -m flare_pose.coach my_flare.mp4 --render coached.mp4     # same thing on the command line
```

Film from the side or front with the whole body in frame. The coach says
whether the flare worked, counts the circles, finds the crash and the body part
that caused it, circles it on the video, and lists the top fixes.

## End to end

```bash
pip install -r requirements.txt
bash run_all.sh                 # download, harvest, train (CPU ok; set DEVICE=cuda if you have a GPU)
python -m flare_pose.coach my_flares.mp4 --model runs/coach/coach.pt
```

Step by step:

| step | command | output |
|---|---|---|
| download | `python -m flare_pose.download -o videos/` | curated list + YouTube searches, ≤15 min, 480p |
| harvest | `python -m flare_pose.harvest videos/*.mp4 -o data/` | `data/labels.csv`, `data/attempts/*.npz`, `data/review.html` |
| review | open `data/review.html`, edit `override` in `data/labels.csv` | `success` / `fail` / `skip` |
| train | `python -m flare_pose.train data/ data_brace/ -o runs/coach` | `coach.pt`, `metrics.json` (grouped-by-video k-fold CV), `cv_predictions.csv` |
| coach | `python -m flare_pose.coach clip.mp4` | per-attempt verdict and tips |

**How attempts are found** (`flare_pose/segment.py`): per frame, in torso lengths
above a running floor estimate: a hand at floor level, both feet off the floor
and apart, head and shoulders up. Runs of such frames ≥0.6 s with at least ¾ of
a leg-swing cycle are attempts (0.4 s of context is added on each side).
**How they are labelled:** circles = leg-swing cycles (the ankles' sideways offset
from the hips; works from side and front views). `short` (<2 circles) or
`hips_low` (median hip height <0.9 torso) ⇒ fail. `bent_legs` (knee <150°) and
`legs_closed` (ankle gap <1.1 torso) are style tags. All thresholds are in
`SegmentRules` / `LabelRules`.

**Honest caveat:** the training labels come from these rules (weak supervision),
so the model mostly learns to reproduce them from the raw pose; reviewing a few
dozen attempts in `review.html` and filling `override` turns them into real labels.

**Data and licensing:** YouTube videos (see `docs/footage.md`) are downloaded for
private research use only and are git-ignored; nothing derived from them is
committed. BRACE keypoints (`tools/brace_to_raw.py`) are an optional extra source
of real breakdancing poses.

## Pinpointing what went wrong (per frame, per body part)

`flare_pose/faults.py` checks every frame of an attempt for faults tied to
specific joints, and `flare_pose/render.py` draws them:

| fault | joints circled | per-frame rule (torso lengths above the floor) |
|---|---|---|
| Hips dropping too low | both hips | mid-hip height < 0.8 |
| Left / right leg not high enough | that knee + ankle | ankle height < 0.5 |
| Left / right knee bent | that knee | knee angle < 140° |
| Legs too close together | both ankles | ankle gap < 0.8 |
| Support arm bending | elbow of the hand on the floor | elbow angle < 140° |

For a failed attempt the **crash** is the first frame where hips or a knee hit
the floor (or the flare posture ends), and the **cause** is the fault most
active in the 0.6 s before it; the coach reports when that fault started.
Per-side leg faults are skipped on frames where the pose model has put both
ankles on the same leg.

The model has a per-frame head (`FlareCoachNet.forward_all`) trained on these
per-frame labels (resampled to 64 steps, mirrored with left/right flips), so at
inference the coach can localise faults from the model; `train.py` reports
per-frame F1 per fault and "blame accuracy" in `metrics.json`.

```bash
python -m flare_pose.coach attempt.mp4 --model runs/coach/coach.pt --render coached.mp4
```

The output video circles and labels the body part at fault on every frame it is
wrong, shows "Going wrong: ..." from the moment the cause starts, freezes on the
crash with the cause circled, and has a fault timeline along the bottom.

---

# flare_pose: video clip → 64 × 17 × 4 pose tensor

Prototype of the preprocessing stage from the CS230 proposal (AI powermove coach
for flares). One trimmed flare attempt goes in; a `(64, 17, 4)` float32 tensor
comes out: 64 time steps, 17 COCO keypoints, features `(x, y, vx, vy)`.

```
video ──► pose model on every frame ──► pick + track the dancer ──► fix L/R swaps
      ──► fill gaps ──► center + scale ──► smooth ──► resample to 64 ──► velocities
```

## Quick start

```bash
pip install -r requirements.txt
python -m flare_pose clips/flare_001.mp4 -o out/ --overlay --plot
python -m flare_pose clips/*.mp4 -o out/                # a whole folder
python -m flare_pose clip.mp4 -o out/ --start 2.0 --end 5.5   # trim in seconds
```

Weights download on first run (RTMPose/YOLOX from `download.openmmlab.com`).

For each clip you get:

| file | contents |
|---|---|
| `out/<name>.npz` | `tensor` (64,17,4), `conf` (64,17), `visible` (64,17) bool, `torso_angle` (64,), `scale`, `fps` |
| `out/<name>.raw.npz` | raw per-frame pixel keypoints + scores, so you can re-normalize without re-running the model |
| `out/<name>.overlay.mp4` | (`--overlay`) skeleton drawn on the video. **Check a few of these by eye.** |
| `out/<name>.png` | (`--plot`) stick figures of every 8th normalized frame |

Re-run only the normalization with different settings (seconds, no model):

```bash
python -m flare_pose out/*.raw.npz --from-raw -o out_clipcenter/ --center clip
```

From Python:

```python
from flare_pose import make_backend, read_video, extract_keypoints, keypoints_to_tensor
frames, fps = read_video("flare.mp4")
raw = extract_keypoints(frames, fps, make_backend("rtmlib", mode="balanced"))
res = keypoints_to_tensor(raw.kpts, raw.conf, raw.fps)
x = res["tensor"]            # (64, 17, 4)
```

## What the numbers mean

* **x, y**: the origin is the dancer's mid-hip and **y points up** (flipped from
  image coordinates). Units are torso lengths (hip-midpoint to shoulder-midpoint),
  so a big dancer close to the camera and a small one far away give the same values.
* **vx, vy**: time derivative of x, y, in torso lengths **per second** of the
  original clip (central differences on the 64-step grid). With
  `--velocity-units frame` they are per resampled step instead; that makes a
  slow and a fast flare of the same shape identical, which throws tempo away.
* **Keypoint order** is COCO: nose, L/R eye, L/R ear, L/R shoulder, L/R elbow,
  L/R wrist, L/R hip, L/R knee, L/R ankle (`flare_pose/skeleton.py`).
* `visible` is False where a joint was filled in by interpolation; joints never
  seen in the whole clip are set to 0. You can feed `conf` or `visible` to the
  model as a mask or a 5th channel.
* `torso_angle` is the hip→shoulder direction in radians: +π/2 upright,
  −π/2 fully inverted. Handy as an extra input or for plotting the spin.

The proposal mentions resizing frames to 256×256. That is not needed here: the
pose model runs on the full-resolution frame and the output coordinates are
normalized to the body, so frame size drops out.

## Inverted and spinning bodies

Flares put the dancer upside down and spinning, which breaks off-the-shelf pose
models in two ways. The pipeline handles both:

1. **Rotation search** (`--rotation`, in `extract.py`). Models are trained mostly
   on upright people and are much worse upside down. The frame is rotated by
   0/90/180/270° (lossless), the model is run on it, keypoints are rotated back,
   and the most confident result is kept.
   * `adaptive` (default): try the upright frame and the rotation that would make
     the *previous* frame's body upright; only if both are unconfident (mean
     score < 0.5) try the rest. About 1–2× the cost of a single pass.
   * `all`: always try all four (4× cost, most robust).
   * `none`: single pass (fastest, use to measure how much rotation helps).
   The overlay video prints which rotation was used per frame.
2. **Left/right swap fix** (`process.fix_left_right_swaps`). Models often swap
   left and right limbs on inverted or back-facing bodies, so a leg teleports
   between frames. For each group (face, arms, legs) separately, if swapping its
   labels fits the previous frame much better, the swap is undone. Disable with
   `--no-swap-fix`.

Normalization is also built for rotation: the scale is the torso length, which
does not change when the body rotates (the 90th percentile over the clip is used
so frames with a foreshortened torso do not shrink it), and the dancer's
orientation is **kept** by default, since "how inverted is the body when" is part
of the move. `--align torso` rotates every frame so the torso points up if you
want the model to see body shape only (the spin is still in `torso_angle`).

## Options worth experimenting with

| flag | default | notes |
|---|---|---|
| `--center` | `frame` | `frame` subtracts each frame's mid-hip (limbs relative to pelvis; removes travel). `clip` subtracts the clip-mean mid-hip, so hip rising and dropping over the attempt stays in the data. Worth trying both for "hip too low". |
| `--align` | `none` | see above |
| `--smooth` | `1.0` | Gaussian temporal smoothing (sigma, in original frames) before differentiating. Raise for jittery clips. |
| `--conf-thr` | `0.3` | keypoints below this are treated as missing and interpolated |
| `--mode` | `balanced` | rtmlib: `lightweight` / `balanced` / `performance` (RTMPose-s / -m / -x) |
| `--backend ultralytics --weights yolo11m-pose.pt` | | alternative model; needs `pip install ultralytics` |
| `--device cuda` | `cpu` | for rtmlib install `onnxruntime-gpu` |

## Tests

```bash
pip install pytest
python -m pytest tests -q
```

The tests use synthetic flares: a stick figure spinning through full turns while
drifting, with noise, dropped joints and injected left/right swaps. They check
the output shape for any clip length, centering and scale, y-up, smooth angle
wrapping through a full spin, that injected swaps are undone exactly, that
`--align torso` removes the spin, velocity units, and (with a fake pose model
that only works on upright bodies) that `adaptive` and `all` rotation search
recover every inverted frame while `none` does not.

## Known limitations / next steps

* **Not yet run on real flare footage.** The sandbox this was written in could
  not download model weights, so the real-model path (`RTMLibBackend`,
  `UltralyticsBackend`) is untested. The first thing to do is run it on 5–10
  clips with `--overlay` and look.
* Expect self-occlusion during flares (the support arm hides the hip, legs cross).
  Short gaps are interpolated; long ones will look smooth but be wrong. Use
  `visible`/`conf` to tell the model.
* Person tracking is simple (bounding-box overlap with the previous frame). With
  other dancers in the circle, trim or crop the clip first.
* 2D only: camera angle changes the numbers. Consider augmenting with horizontal
  flips (swap x sign and apply `FLIP_PERM` to the joints) and small rotations.
* Trimming to one attempt is manual (`--start/--end`).
