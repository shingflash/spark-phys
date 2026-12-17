# -*- coding: utf-8 -*-
"""Self-excited physical loop: LED level action -> webcam brightness feedback.

Data: synchronized capture (serial P levels + webcam, manual exposure, same PC clock),
stored as <data-dir>/<name>_dataset.npz (act / roi_b / ...).
Task: given W frames of (brightness, action) history and the next H action levels,
      predict the next H brightness frames.
Baselines: persistence, action-only ridge, TCN (action-conditioned), TCN-no-action.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_ACT = 5


def load_signals(name, data_dir):
    ds = np.load(os.path.join(data_dir, name + "_dataset.npz"))
    fts = ds["fts"]
    act = ds["act"].astype(np.int64)
    gm = ds["gm"].astype(np.float32)
    if "roi_b" in ds.files and np.isfinite(ds["roi_b"]).all():
        roi_b = ds["roi_b"].astype(np.float32)
        roi_px = int(ds["roi_own_mask"].sum()) if "roi_own_mask" in ds.files else -1
    else:
        # fallback for a freshly captured round that has not been analysed yet
        fr = np.load(os.path.join(data_dir, name + "_frames.npy"))
        cm = np.load(os.path.join(data_dir, name + "_corr_map.npy"))
        roi = np.abs(cm) > 0.8
        roi_px = int(roi.sum())
        roi_b = fr.astype(np.float32).mean(axis=3)[:, roi].mean(axis=1).astype(np.float32)
    print("ROI pixels:", roi_px, "| roi brightness mean %.1f std %.1f"
          % (roi_b.mean(), roi_b.std()))
    return fts, act, gm, roi_b


def segments(mask):
    segs = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            segs.append((start, i))
            start = None
    if start is not None:
        segs.append((start, len(mask)))
    return [s for s in segs if s[1] - s[0] > 40]


def make_windows(seg_list, b, act, W, H, stride=1):
    """Returns x_seq [N, W+H, ch], y [N, H], plus index metadata."""
    xs, ys, meta = [], [], []
    for si, (a, z) in enumerate(seg_list):
        n = z - a
        for s in range(0, n - W - H + 1, stride):
            i0 = a + s
            b_hist = b[i0:i0 + W]
            a_hist = act[i0:i0 + W]
            a_fut = act[i0 + W:i0 + W + H]
            b_fut = b[i0 + W:i0 + W + H]
            oh_h = np.eye(N_ACT, dtype=np.float32)[a_hist]
            oh_f = np.eye(N_ACT, dtype=np.float32)[a_fut]
            seq = np.zeros((W + H, 1 + N_ACT), np.float32)
            seq[:W, 0] = b_hist
            seq[:W, 1:] = oh_h
            seq[W:, 1:] = oh_f
            xs.append(seq)
            ys.append(b_fut)
            meta.append((i0, si))
    return (np.array(xs, np.float32), np.array(ys, np.float32), np.array(meta))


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

    def forward(self, x):  # [B, T, C]
        h = x.transpose(1, 2)
        for conv, pad in zip(self.convs, self.pads):
            h = torch.relu(conv(F.pad(h, (pad, 0))))
        return self.head(h[:, :, -1])


def train_model(model, Xtr, Ytr, Xva, Yva, seed, epochs=300, lr=2e-3, bs=128):
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.RandomState(seed + 7)
    best = None
    best_state = None
    n = len(Xtr)
    for ep in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, bs):
            j = idx[s:s + bs]
            xb = torch.from_numpy(Xtr[j])
            yb = torch.from_numpy(Ytr[j])
            opt.zero_grad()
            loss = F.mse_loss(model(xb), yb)
            loss.backward()
            opt.step()
        with torch.no_grad():
            va = F.mse_loss(model(torch.from_numpy(Xva)), torch.from_numpy(Yva)).item()
        if best is None or va < best:
            best = va
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best


def pred(model, X, bs=1024):
    outs = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            outs.append(model(torch.from_numpy(X[s:s + bs])).numpy())
    return np.concatenate(outs)


def mse(a, b):
    return float(((a - b) ** 2).mean())


def r2(a, b):
    return float(1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results_camera"))
    ap.add_argument("--name", default="selfex_cam_1930")
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--W", type=int, default=30)
    ap.add_argument("--H", type=int, default=15)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    fts, act, gm, b = load_signals(args.name, args.data_dir)
    segs = segments(act >= 0)
    print("segments:", segs, "P frames:", int((act >= 0).sum()))
    if len(segs) < 2:
        print("need >=2 P segments")
        return

    # split: block1 -> train; block2 -> val (first 40%) / test (last 60%)
    tr_segs = [segs[0]]
    b2 = segs[1]
    cut = b2[0] + int((b2[1] - b2[0]) * 0.4)
    va_segs = [(b2[0], cut)]
    te_segs = [(cut, b2[1])]

    Xtr, Ytr, _ = make_windows(tr_segs, b, act, args.W, args.H)
    Xva, Yva, _ = make_windows(va_segs, b, act, args.W, args.H)
    Xte, Yte, _ = make_windows(te_segs, b, act, args.W, args.H)
    print("windows: train %d val %d test %d" % (len(Xtr), len(Xva), len(Xte)))

    # normalize brightness by train stats
    mu = float(b[tr_segs[0][0]:tr_segs[0][1]].mean())
    sd = float(b[tr_segs[0][0]:tr_segs[0][1]].std())
    bn = lambda z: (z - mu) / sd
    Ytr_n = bn(Ytr)
    Yva_n = bn(Yva)
    Yte_n = bn(Yte)
    Xtr_n = Xtr.copy()
    Xva_n = Xva.copy()
    Xte_n = Xte.copy()
    for X in (Xtr_n, Xva_n, Xte_n):
        X[:, :, 0] = bn(X[:, :, 0] * 1.0)  # already absolute brightness in ch0
    print("brightness mu %.2f sd %.2f" % (mu, sd))

    res = {"config": vars(args), "brightness_mu": mu, "brightness_sd": sd,
           "windows": {"train": len(Xtr), "val": len(Xva), "test": len(Xte)},
           "models": {}}

    # persistence baseline: future = last observed frame
    last = Xte_n[:, args.W - 1, 0:1] * np.ones((1, args.H), np.float32)
    res["models"]["persistence"] = {"mse": mse(last, Yte_n), "r2": r2(last, Yte_n)}

    # action-only ridge: features = one-hot of future actions + current level
    def feats(X):
        fut = X[:, args.W:, 1:].reshape(len(X), -1)
        cur = X[:, args.W - 1, 1:]
        return np.concatenate([fut, cur], axis=1)

    for alpha in (0.1, 1.0, 10.0, 100.0):
        A = feats(Xtr_n).astype(np.float64)
        At = np.concatenate([A, np.ones((len(A), 1))], 1)
        w = np.linalg.solve(At.T @ At + alpha * np.eye(At.shape[1]),
                            At.T @ Ytr_n.astype(np.float64))
        Ate = np.concatenate([feats(Xte_n).astype(np.float64),
                              np.ones((len(Xte_n), 1))], 1)
        p = (Ate @ w).astype(np.float32)
        res["models"]["ridge_action_%.1f" % alpha] = {"mse": mse(p, Yte_n), "r2": r2(p, Yte_n)}

    # best ridge by val
    best_r = None
    for alpha in (0.1, 1.0, 10.0, 100.0):
        A = feats(Xtr_n).astype(np.float64)
        At = np.concatenate([A, np.ones((len(A), 1))], 1)
        w = np.linalg.solve(At.T @ At + alpha * np.eye(At.shape[1]),
                            At.T @ Ytr_n.astype(np.float64))
        Ate = np.concatenate([feats(Xva_n).astype(np.float64),
                              np.ones((len(Xva_n), 1))], 1)
        pv = (Ate @ w).astype(np.float32)
        m = mse(pv, Yva_n)
        if best_r is None or m < best_r[0]:
            best_r = (m, alpha, w)
    alpha = best_r[1]
    Ate = np.concatenate([feats(Xte_n).astype(np.float64),
                          np.ones((len(Xte_n), 1))], 1)
    p = (Ate @ best_r[2]).astype(np.float32)
    res["models"]["ridge_action_best"] = {"alpha": alpha, "mse": mse(p, Yte_n),
                                          "r2": r2(p, Yte_n)}

    # neural models (3 seeds)
    for name, drop_action in (("tcn_action", False), ("tcn_noaction", True)):
        Xa, Xb, Xc = Xtr_n.copy(), Xva_n.copy(), Xte_n.copy()
        if drop_action:
            for X in (Xa, Xb, Xc):
                X[:, :, 1:] = 0.0
        all_te, all_va = [], []
        first_te = None
        for seed in range(args.seeds):
            model = CamTCN(n_out=args.H)
            model, bv = train_model(model, Xa, Ytr_n, Xb, Yva_n, seed, epochs=args.epochs)
            pte = pred(model, Xc)
            all_te.append(mse(pte, Yte_n))
            all_va.append(bv)
            if seed == 0:
                first_te = pte
                if name == "tcn_action":
                    _, _, te_meta = make_windows(te_segs, b, act, args.W, args.H)
                    np.savez(os.path.join(args.out_dir, "tcn_test_pred.npz"),
                             i0=te_meta[:, 0], y_true=Yte_n, y_pred=pte,
                             y_hist=b[te_meta[:, 0] + args.W - 1])
        entry = {"seeds": [mse_ for mse_ in all_te],
                 "mse_mean": float(np.mean(all_te)),
                 "mse_std": float(np.std(all_te)),
                 "mse_seed0": all_te[0],
                 "r2_seed0": r2(first_te, Yte_n)}
        res["models"][name] = entry
        print(name, entry)

    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res["models"], indent=1))


if __name__ == "__main__":
    main()
