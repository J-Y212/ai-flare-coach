"""Train and evaluate the flare coach on harvested attempts.

    python -m flare_pose.train data/ [data_brace/ ...] -o runs/coach

Reads <dir>/labels.csv + <dir>/attempts/*.npz from each dataset dir. The label
is `override` when filled (success / fail / skip) else the automatic label.
Evaluation is grouped k-fold by source video, so attempts from one video never
appear in both train and test. Then a final model is trained on everything and
saved to <out>/coach.pt with the metrics in <out>/metrics.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import FlareCoachNet, augment, features
from .faults import FAULT_FLIP, FAULT_GROUP, FAULTS, GROUPS
from .segment import TAGS


def load_dataset(dirs):
    X, C, Y, G, ids = [], [], [], [], []
    for d in map(Path, dirs):
        with open(d / "labels.csv", newline="") as f:
            for r in csv.DictReader(f):
                lab = (r.get("override") or r["auto_label"]).strip().lower()
                if lab not in ("success", "fail"):
                    continue
                p = d / "attempts" / f"{r['id']}.npz"
                if not p.exists():
                    continue
                z = np.load(p)
                tags_s = r.get("override_tags") or r.get("auto_tags") or ""
                tags = [t in tags_s.split(";") for t in TAGS]
                X.append(z["tensor"]), C.append(z["conf"])
                Y.append([lab == "success"] + tags)
                # BRACE clips are named brace_<youtube id>_<start>-<end>_<move>: group by the
                # YouTube video so clips of one dancer/battle never straddle train and test.
                G.append(re.sub(r"^(brace_.+?)_\d+-\d+_\w+$", r"\1", r["video"])), ids.append(r["id"])
    return (np.array(X, np.float32), np.array(C, np.float32), np.array(Y, np.float32),
            np.array(G), ids)


def load_frame_labels(dirs, ids, T=64):
    """(N, T, len(FAULTS)) per-frame fault labels and (N,) mask of attempts that have them."""
    Fl, M = np.zeros((len(ids), T, len(FAULTS)), np.float32), np.zeros(len(ids), bool)
    for n, i in enumerate(ids):
        for d in map(Path, dirs):
            p = d / "attempts" / f"{i}.npz"
            if p.exists():
                z = np.load(p)
                if "frame_faults" in z.files and z["frame_faults"].shape == (T, len(FAULTS)):
                    Fl[n], M[n] = z["frame_faults"], True
                break
    return Fl, M


def load_cause_labels(dirs, ids, T=64):
    """Crash cause (index into FAULTS, -1 = none) and crash position on the T-step grid (-1 = none)."""
    rows = {}
    for d in map(Path, dirs):
        p = d / "labels.csv"
        if p.exists():
            with open(p, newline="") as f:
                rows.update({r["id"]: r for r in csv.DictReader(f)})
    cause, crash = np.full(len(ids), -1), np.full(len(ids), -1)
    human = np.zeros(len(ids), bool)
    reviewer = np.array([""] * len(ids), dtype=object)
    for n, i in enumerate(ids):
        r = rows.get(i, {})
        lab = (r.get("override") or r.get("auto_label") or "").strip().lower()
        c = (r.get("override_cause") or r.get("cause") or "").strip()
        if lab == "fail" and c in FAULTS and r.get("crash_s"):
            s0, s1, cs = float(r["start_s"]), float(r["end_s"]), float(r["crash_s"])
            cause[n] = FAULT_GROUP[FAULTS.index(c)]  # body-part group; side is not learned
            human[n] = bool((r.get("override_cause") or "").strip())
            reviewer[n] = (r.get("reviewer") or "unspecified").strip()
            crash[n] = int(round(np.clip((cs - s0) / max(1e-6, s1 - s0), 0, 1) * (T - 1)))
    return cause, crash, human, reviewer


def auc(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    if y.all() or (~y).all():
        return float("nan")
    r = np.argsort(np.argsort(s)) + 1
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def f1(y, p):
    tp = (y & p).sum()
    return float(2 * tp / (y.sum() + p.sum())) if (y.sum() + p.sum()) else float("nan")


def fit(X, C, Y, epochs=60, lr=2e-3, seed=0, device="cpu", Fl=None, M=None, frame_weight=1.0,
        cause=None, cause_weight=1.0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = FlareCoachNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    pos = Y.mean(0).clip(0.05, 0.95)
    pos_weight = torch.tensor((1 - pos) / pos, dtype=torch.float32, device=device)
    if Fl is not None and M is not None and M.any():
        fp = Fl[M].reshape(-1, Fl.shape[-1]).mean(0).clip(0.02, 0.98)
        fpos = torch.tensor((1 - fp) / fp, dtype=torch.float32, device=device).clamp(max=10)
    else:
        Fl = None
    cw = None
    if cause is not None and (cause >= 0).any():
        # mild class weighting (inverse square root of frequency)
        cnt = np.bincount(cause[cause >= 0], minlength=len(GROUPS)).astype(float) + 1
        w = 1 / np.sqrt(cnt)
        cw = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)
    n, bs = len(X), 32
    for _ in range(epochs):
        model.train()
        for b in np.array_split(rng.permutation(n), max(1, n // bs)):
            aug = [augment(X[i], C[i], rng, return_flip=True) for i in b]
            xb = torch.tensor(np.stack([features(a[0], a[1]) for a in aug]), device=device)
            if Fl is not None:
                # mirror / shift per-frame labels the same way as the input
                Fb = np.stack([np.roll(Fl[i][:, FAULT_FLIP] if a[2] else Fl[i], a[3], 0)
                               for i, a in zip(b, aug)])
            yb = torch.tensor(Y[b], device=device)
            clip, frame, cause_logits = model.forward_all(xb, return_cause=True)
            loss = F.binary_cross_entropy_with_logits(clip, yb, pos_weight=pos_weight)
            if cw is not None:
                cb = np.array([cause[i] for i in b])  # groups are side-free: flips don't change them
                has = cb >= 0
                if has.any():
                    loss = loss + cause_weight * F.cross_entropy(
                        cause_logits[torch.tensor(has, device=device)],
                        torch.tensor(cb[has], device=device), weight=cw, label_smoothing=0.05)
            if Fl is not None and M[b].any():
                # per-frame body-part fault labels (only attempts that have them)
                fb = torch.tensor(Fb[M[b]], device=device)
                loss = loss + frame_weight * F.binary_cross_entropy_with_logits(
                    frame[torch.tensor(M[b], device=device)], fb, pos_weight=fpos)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return model


@torch.no_grad()
def predict(model, X, C, device="cpu", frames=False):
    model.eval()
    xb = torch.tensor(np.stack([features(x, c) for x, c in zip(X, C)]), device=device)
    clip, frame, cause = model.forward_all(xb, return_cause=True)
    if frames:
        return (torch.sigmoid(clip).cpu().numpy(), torch.sigmoid(frame).cpu().numpy(),
                torch.softmax(cause, -1).cpu().numpy())
    return torch.sigmoid(clip).cpu().numpy()


def evaluate_frames(Fl, PF):
    """Per-frame F1 per body-part fault."""
    m = {}
    for j, name in enumerate(FAULTS):
        m[f"frame_f1_{name}"] = f1(Fl[..., j] > 0.5, PF[..., j] > 0.5)
    # how often the fault active longest over the whole attempt matches (not crash blame)
    has = Fl.sum(1).max(-1) > 0
    if has.any():
        m["dominant_fault_agreement"] = float((Fl[has].sum(1).argmax(-1) == PF[has].sum(1).argmax(-1)).mean())
    return m


def window_blame(PF, crash, lookback=8):
    """Blame group from per-frame probabilities: most probable group just before the crash."""
    out = np.zeros((len(PF), len(GROUPS)))
    for n, (pf, c) in enumerate(zip(PF, crash)):
        c = int(c) if c >= 0 else len(pf) - 1
        w = pf[max(0, c - lookback):c + 1].mean(0)
        for j, g in enumerate(FAULT_GROUP):
            out[n, g] = max(out[n, g], w[j])
    return out / np.clip(out.sum(-1, keepdims=True), 1e-9, None)


def evaluate_blame(cause, PC, PF, crash):
    """Crash-cause (body-part group) metrics on failed attempts that have a cause label."""
    ok = cause >= 0
    if not ok.any():
        return {}
    y, pc = cause[ok], PC[ok]
    pw = window_blame(PF[ok], crash[ok])
    comb = pc * pw
    top2 = np.argsort(-pc, -1)[:, :2]
    return {"blame_n": int(ok.sum()), "blame_classes": GROUPS,
            "blame_accuracy": float((pc.argmax(-1) == y).mean()),
            "blame_top2_accuracy": float((top2 == y[:, None]).any(-1).mean()),
            "blame_accuracy_from_frame_head": float((pw.argmax(-1) == y).mean()),
            "blame_accuracy_combined": float((comb.argmax(-1) == y).mean()),
            "blame_majority_baseline": float(np.bincount(y).max() / len(y)),
            "blame_label_counts": {GROUPS[i]: int(c) for i, c in enumerate(np.bincount(y, minlength=len(GROUPS)))},
            "blame_recall_per_cause": {GROUPS[i]: float((pc.argmax(-1)[y == i] == i).mean())
                                       for i in range(len(GROUPS)) if (y == i).any()}}


def evaluate(Y, P):
    y, p = Y[:, 0] > 0.5, P[:, 0]
    acc = float(((p > 0.5) == y).mean())
    bal = float(np.nanmean([((p > 0.5) == y)[y].mean() if y.any() else np.nan,
                            ((p > 0.5) == y)[~y].mean() if (~y).any() else np.nan]))
    m = {"n": int(len(y)), "success_rate": float(y.mean()),
         "accuracy": acc, "balanced_accuracy": bal, "auc": auc(y, p),
         "majority_baseline_accuracy": float(max(y.mean(), 1 - y.mean()))}
    for j, t in enumerate(TAGS):
        m[f"f1_{t}"] = f1(Y[:, j + 1] > 0.5, P[:, j + 1] > 0.5)
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("-o", "--out", default="runs/coach")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    X, C, Y, G, ids = load_dataset(args.dirs)
    if len(X) < 4:
        raise SystemExit(f"only {len(X)} labelled attempts; harvest more videos first")
    print(f"{len(X)} attempts from {len(set(G))} videos, {Y[:, 0].mean():.0%} success")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Fl, M = load_frame_labels(args.dirs, ids, X.shape[1])
    print(f"{M.sum()} attempts have per-frame body-part fault labels")
    PF = np.full(Fl.shape, np.nan, np.float32)
    cause, crash, human, reviewer = load_cause_labels(args.dirs, ids, X.shape[1])
    PC = np.full((len(X), len(GROUPS)), np.nan, np.float32)
    print(f"{(cause >= 0).sum()} failed attempts have a crash-cause label")

    vids = np.array(sorted(set(G)))
    rng = np.random.default_rng(0)
    rng.shuffle(vids)
    k = min(args.folds, len(vids))
    P = np.full_like(Y, np.nan)
    if k >= 2:
        for f, test_v in enumerate(np.array_split(vids, k)):
            te = np.isin(G, test_v)
            if te.all() or not te.any():
                continue
            model = fit(X[~te], C[~te], Y[~te], args.epochs, device=args.device, seed=f,
                        Fl=Fl[~te], M=M[~te], cause=cause[~te])
            P[te], PF[te], PC[te] = predict(model, X[te], C[te], args.device, frames=True)
            print(f"fold {f}: {te.sum()} test attempts, "
                  f"acc {((P[te, 0] > .5) == (Y[te, 0] > .5)).mean():.2f}")
    ok = ~np.isnan(P[:, 0])
    metrics = {"cv": evaluate(Y[ok], P[ok]) if ok.any() else None,
               "folds": k, "videos": int(len(vids)), "tags": TAGS, "faults": FAULTS}
    okf = ok & M
    if okf.any():
        metrics["cv_frames"] = evaluate_frames(Fl[okf], PF[okf])
        print(json.dumps(metrics["cv_frames"], indent=1))
    if ok.any():
        metrics["cv_blame"] = evaluate_blame(cause[ok], PC[ok], PF[ok], crash[ok])
        print(json.dumps(metrics["cv_blame"], indent=1))
        if (ok & human).any():
            # rows with override_cause were checked by eye (see the `reviewer` column:
            # a person, or Claude looking at the frames around the crash)
            metrics["cv_blame_checked"] = evaluate_blame(cause[ok & human], PC[ok & human],
                                                         PF[ok & human], crash[ok & human])
            metrics["cv_blame_checked"]["reviewers"] = sorted(set(reviewer[ok & human]))
            print("checked by eye:", json.dumps(metrics["cv_blame_checked"], indent=1))
    print(json.dumps(metrics["cv"], indent=1))

    model = fit(X, C, Y, args.epochs, device=args.device, Fl=Fl, M=M, cause=cause)
    torch.save({"state_dict": model.state_dict(), "tags": TAGS, "faults": FAULTS}, out / "coach.pt")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    with open(out / "cv_predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "video", "label_success", "p_success"] + [f"p_{t}" for t in TAGS]
                   + ["label_cause", "pred_cause", "p_pred_cause"])
        for i in range(len(ids)):
            pc = PC[i]
            pred = GROUPS[int(np.nanargmax(pc))] if np.isfinite(pc).all() else ""
            w.writerow([ids[i], G[i], int(Y[i, 0])] + [f"{v:.3f}" for v in P[i]]
                       + [GROUPS[cause[i]] if cause[i] >= 0 else "", pred,
                          f"{np.nanmax(pc):.3f}" if pred else ""])
    print(f"saved {out / 'coach.pt'}")


if __name__ == "__main__":
    main()
