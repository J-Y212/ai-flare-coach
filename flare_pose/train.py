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


def auc(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    if y.all() or (~y).all():
        return float("nan")
    r = np.argsort(np.argsort(s)) + 1
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def f1(y, p):
    tp = (y & p).sum()
    return float(2 * tp / (y.sum() + p.sum())) if (y.sum() + p.sum()) else float("nan")


def fit(X, C, Y, epochs=60, lr=2e-3, seed=0, device="cpu"):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = FlareCoachNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    pos = Y.mean(0).clip(0.05, 0.95)
    pos_weight = torch.tensor((1 - pos) / pos, dtype=torch.float32, device=device)
    n, bs = len(X), 32
    for _ in range(epochs):
        model.train()
        for b in np.array_split(rng.permutation(n), max(1, n // bs)):
            xb = np.stack([features(*augment(X[i], C[i], rng)) for i in b])
            xb = torch.tensor(xb, device=device)
            yb = torch.tensor(Y[b], device=device)
            loss = F.binary_cross_entropy_with_logits(model(xb), yb, pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return model


@torch.no_grad()
def predict(model, X, C, device="cpu"):
    model.eval()
    xb = torch.tensor(np.stack([features(x, c) for x, c in zip(X, C)]), device=device)
    return torch.sigmoid(model(xb)).cpu().numpy()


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
            model = fit(X[~te], C[~te], Y[~te], args.epochs, device=args.device, seed=f)
            P[te] = predict(model, X[te], C[te], args.device)
            print(f"fold {f}: {te.sum()} test attempts, "
                  f"acc {((P[te, 0] > .5) == (Y[te, 0] > .5)).mean():.2f}")
    ok = ~np.isnan(P[:, 0])
    metrics = {"cv": evaluate(Y[ok], P[ok]) if ok.any() else None,
               "folds": k, "videos": int(len(vids)), "tags": TAGS}
    print(json.dumps(metrics["cv"], indent=1))

    model = fit(X, C, Y, args.epochs, device=args.device)
    torch.save({"state_dict": model.state_dict(), "tags": TAGS}, out / "coach.pt")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    with open(out / "cv_predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "video", "label_success", "p_success"] + [f"p_{t}" for t in TAGS])
        for i in range(len(ids)):
            w.writerow([ids[i], G[i], int(Y[i, 0])] + [f"{v:.3f}" for v in P[i]])
    print(f"saved {out / 'coach.pt'}")


if __name__ == "__main__":
    main()
