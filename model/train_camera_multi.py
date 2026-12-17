# -*- coding: utf-8 -*-
"""Cross-round / cross-position evaluation across multiple LED->camera rounds.

Usage:
  python train_camera_multi.py --pairs orig:dist,dist:orig [--seeds 3] [--epochs 250]
Rounds (tag -> data name):
  orig  = selfex_cam_1930     (reference position)
  orig2 = selfex_cam_r2_orig  (same position, re-record)
  dist  = selfex_cam_r3_dist  (distance changed)
  close = selfex_cam_r4_close (LED pressed onto the lens, saturated)
  far   = selfex_cam_r5_far   (far, ~two palms away)
Brightness = mean over the fixed ROI chosen on the reference round from
<orig>_dataset.npz['roi_fixed_mask'] (|corr|>0.8 on the reference round), stored per
round as ['roi_fixed']. Each direction is trained on the source round (80/20
train/val), tested on ALL P-block windows of the target round, and normalised by
the source round's train statistics (mu/sd).
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_ACT = 5
ROUNDS = {
    "orig": "selfex_cam_1930",
    "orig2": "selfex_cam_r2_orig",
    "dist": "selfex_cam_r3_dist",
    "close": "selfex_cam_r4_close",
    "far": "selfex_cam_r5_far",
}
ROI_FROM = "orig"


def load_round(name, data_dir):
    ds = np.load(os.path.join(data_dir, name + "_dataset.npz"))
    if "roi_fixed" in ds.files:
        b = ds["roi_fixed"].astype(np.float32)
    else:
        # fallback for fresh captures: needs frames + reference corr map
        fr = np.load(os.path.join(data_dir, name + "_frames.npy"))
        ref = np.load(os.path.join(data_dir, ROUNDS[ROI_FROM] + "_corr_map.npy"))
        roi = np.abs(ref) > 0.8
        b = fr.astype(np.float32).mean(axis=3)[:, roi].mean(axis=1).astype(np.float32)
    return {"name": name, "fts": ds["fts"], "act": ds["act"].astype(np.int64), "b": b}


def segments(mask, min_len=40):
    segs, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > min_len:
                segs.append((start, i))
            start = None
    if start is not None and len(mask) - start > min_len:
        segs.append((start, len(mask)))
    return segs


def windows(segs, b, act, W, H):
    xs, ys = [], []
    for a, z in segs:
        for s in range(0, z - a - W - H + 1):
            i0 = a + s
            seq = np.zeros((W + H, 1 + N_ACT), np.float32)
            seq[:W, 0] = b[i0:i0 + W]
            seq[:W, 1:] = np.eye(N_ACT)[act[i0:i0 + W]]
            seq[W:, 1:] = np.eye(N_ACT)[act[i0 + W:i0 + W + H]]
            xs.append(seq)
            ys.append(b[i0 + W:i0 + W + H])
    return np.array(xs, np.float32), np.array(ys, np.float32)


class CamTCN(nn.Module):
    def __init__(self, n_in=1 + N_ACT, n_out=15, hidden=48, kernel=5,
                 dilations=(1, 2, 4, 8)):
        super().__init__()
        self.convs = nn.ModuleList()
        self.pads = []
        c = n_in
        for d in dilations:
            self.convs.append(nn.Conv1d(c, hidden, kernel, dilation=d))
            self.pads.append((kernel - 1) * d)
            c = hidden
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Linear(hidden, n_out))

    def forward(self, x):
        h = x.transpose(1, 2)
        for conv, pad in zip(self.convs, self.pads):
            h = torch.relu(conv(F.pad(h, (pad, 0))))
        return self.head(h[:, :, -1])


def train(model, Xtr, Ytr, Xva, Yva, seed, epochs, lr=2e-3, bs=128):
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.RandomState(seed + 7)
    best, best_state = None, None
    for ep in range(epochs):
        idx = rng.permutation(len(Xtr))
        for s in range(0, len(Xtr), bs):
            j = idx[s:s + bs]
            opt.zero_grad()
            loss = F.mse_loss(model(torch.from_numpy(Xtr[j])), torch.from_numpy(Ytr[j]))
            loss.backward()
            opt.step()
        with torch.no_grad():
            va = F.mse_loss(model(torch.from_numpy(Xva)), torch.from_numpy(Yva)).item()
        if best is None or va < best:
            best = va
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def pred(model, X, bs=1024):
    outs = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            outs.append(model(torch.from_numpy(X[s:s + bs])).numpy())
    return np.concatenate(outs)


def mse(a, b):
    return float(((a - b) ** 2).mean())


def r2s(a, b):
    return float(1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum())


def ridge_eval(Xtr, Ytr, Xte, Yte, W):
    def feats(X):
        fut = X[:, W:, 1:].reshape(len(X), -1)
        cur = X[:, W - 1, 1:]
        return np.concatenate([fut, cur], axis=1).astype(np.float64)
    A = feats(Xtr)
    At = np.concatenate([A, np.ones((len(A), 1))], 1)
    k = int(len(Xtr) * 0.8)
    Atr, Ava = At[:k], At[k:]
    best = None
    for alpha in (0.1, 1.0, 10.0, 100.0):
        w = np.linalg.solve(Atr.T @ Atr + alpha * np.eye(Atr.shape[1]),
                            Atr.T @ Ytr[:k].astype(np.float64))
        mv = mse(Ava @ w, Ytr[k:])
        if best is None or mv < best[0]:
            best = (mv, alpha)
    alpha = best[1]
    w = np.linalg.solve(At.T @ At + alpha * np.eye(At.shape[1]),
                        At.T @ Ytr.astype(np.float64))
    Ate = np.concatenate([feats(Xte), np.ones((len(Xte), 1))], 1)
    p = (Ate @ w).astype(np.float32)
    return {"alpha": alpha, "mse": mse(p, Yte), "r2": r2s(p, Yte)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="orig:orig2,orig2:orig")
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results_camera"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=250)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    W, H = 30, 15
    ref = np.load(os.path.join(args.data_dir, ROUNDS[ROI_FROM] + "_dataset.npz"))
    m = ref["roi_fixed_mask"] if "roi_fixed_mask" in ref.files else (
        np.abs(np.load(os.path.join(args.data_dir,
                                    ROUNDS[ROI_FROM] + "_corr_map.npy"))) > 0.8)
    roi_px = int(m.sum())
    print("ROI pixels", roi_px, "of", int(m.size))
    cache = {}

    def get(tag):
        if tag not in cache:
            r = load_round(ROUNDS[tag], args.data_dir)
            r["segs"] = segments(r["act"] >= 0)
            cache[tag] = r
        return cache[tag]

    path = os.path.join(args.out_dir, "metrics_multi.json")
    res = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {"models": {}}
    res.setdefault("config", {})["W"] = W
    res["config"]["H"] = H
    res["config"]["roi_pixels"] = roi_px
    res["config"]["roi_from"] = ROI_FROM

    for pair in args.pairs.split(","):
        tr_tag, te_tag = pair.split(":")
        tr, te = get(tr_tag), get(te_tag)
        tag = "%s_to_%s" % (tr_tag, te_tag)
        mu = float(tr["b"][tr["act"] >= 0].mean())
        sd = float(tr["b"][tr["act"] >= 0].std())
        btr = (tr["b"] - mu) / sd
        bte = (te["b"] - mu) / sd
        Xtr, Ytr = windows(tr["segs"], btr, tr["act"], W, H)
        Xte, Yte = windows(te["segs"], bte, te["act"], W, H)
        k = int(len(Xtr) * 0.8)
        Xva, Yva = Xtr[k:], Ytr[k:]
        Xtr, Ytr = Xtr[:k], Ytr[:k]
        print("\n[%s] train %d val %d test %d mu %.1f sd %.1f"
              % (tag, len(Xtr), len(Xva), len(Xte), mu, sd))
        entry = {"mu": mu, "sd": sd,
                 "windows": {"train": int(len(Xtr)), "val": int(len(Xva)), "test": int(len(Xte))}}
        p = np.repeat(Xte[:, W - 1, 0:1], H, axis=1)
        entry["persistence"] = {"mse": mse(p, Yte), "r2": r2s(p, Yte)}
        entry["ridge_action"] = ridge_eval(Xtr, Ytr, Xte, Yte, W)
        for name, drop in (("tcn_action", False), ("tcn_noaction", True)):
            Xa, Xb, Xc = Xtr.copy(), Xva.copy(), Xte.copy()
            if drop:
                for X in (Xa, Xb, Xc):
                    X[:, :, 1:] = 0.0
            ms, r2s0 = [], None
            for seed in range(args.seeds):
                model = CamTCN(n_out=H)
                model = train(model, Xa, Ytr, Xb, Yva, seed, args.epochs)
                p = pred(model, Xc)
                ms.append(mse(p, Yte))
                if seed == 0:
                    r2s0 = r2s(p, Yte)
            entry[name] = {"seeds": ms, "mse_mean": float(np.mean(ms)),
                           "mse_std": float(np.std(ms)), "r2_seed0": r2s0}
            print(name, entry[name])
        print("persistence", entry["persistence"])
        print("ridge_action", entry["ridge_action"])
        res["models"][tag] = entry
        # re-read right before writing so concurrent jobs do not lose each other's pairs
        cur = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {"models": {}}
        cur.setdefault("models", {})[tag] = entry
        cur.setdefault("config", {}).update(res["config"])
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(cur, fh, indent=2)
        os.replace(tmp, path)
    print("saved", path)


if __name__ == "__main__":
    main()
