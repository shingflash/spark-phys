# -*- coding: utf-8 -*-
"""Analyse a synchronised webcam + serial LED self-excitation capture.

Reads <name>_frames.npy / _fts.npy / _serial.txt and writes <name>_dataset.npz with
  fts, gm, act (per frame LED level, -1 outside the P phase), P (t, level),
  roi_b (own round, pixels whose corr>0.8 on this round),
  roi_fixed (same fixed ROI as the reference round, for cross-round evaluation),
  roi_own_mask, roi_fixed_mask.
The fixed ROI is taken from --roi-from round's corr map (|corr|>0.8), the reference
position used for all cross-position comparisons (default: selfex_cam_1930).
"""
from __future__ import annotations

import argparse
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_DEFAULT = "selfex_cam_1930"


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="selfex_cam")
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--roi-from", default=REF_DEFAULT,
                    help="round name whose corr map defines the fixed ROI")
    args = ap.parse_args()
    d = args.data_dir
    fr = np.load(os.path.join(d, args.name + "_frames.npy"))
    fts = np.load(os.path.join(d, args.name + "_fts.npy"))
    P, S = [], []
    for ln in open(os.path.join(d, args.name + "_serial.txt"), encoding="utf-8"):
        t, rest = ln.rstrip("\n").split("\t", 1)
        t = float(t)
        p = rest.split(",")
        if p[0] == "P" and len(p) == 3:
            P.append((t, int(p[2])))
        elif p[0] == "S" and len(p) >= 3 and p[2].isdigit():
            S.append((t, int(p[2])))
    P = np.array(P, np.float64)
    S = np.array(S, np.float64)
    if len(P) == 0:
        raise SystemExit("no P lines in " + args.name)
    gaps = np.diff(P[:, 0])
    cuts = np.where(gaps > 1.0)[0]
    pstarts = [0] + [int(c) + 1 for c in cuts]
    pends = [int(c) for c in cuts] + [len(P) - 1]

    act = np.full(len(fts), -1, np.int16)
    for a, b in zip(pstarts, pends):
        tA, tB = P[a, 0], P[b, 0] + 0.25
        m = (fts >= tA) & (fts <= tB)
        idx = np.clip(np.searchsorted(P[:, 0], fts[m]) - 1, 0, len(P) - 1)
        act[m] = P[idx, 1].astype(np.int16)

    g = fr.astype(np.float32).mean(axis=3)
    gm = g.mean(axis=(1, 2))
    print("frames %d fts %.1fs P lines %d blocks %d S lines %d"
          % (len(fts), fts[-1] - fts[0], len(P), len(pstarts), len(S)))
    for a, b in zip(pstarts, pends):
        print("  P block rel %.1f..%.1f s steps %d levels %s"
              % (P[a, 0] - fts[0], P[b, 0] - fts[0], b - a + 1,
                 np.bincount(P[a:b + 1, 1].astype(int), minlength=5).tolist()))
    if len(S):
        print("S lines rel", np.round(S[:, 0] - fts[0], 1).tolist(),
              S[:, 1].astype(int).tolist())

    sel = act >= 0
    print("frames in P blocks %d / %d" % (int(sel.sum()), len(fts)))
    cm = None
    if sel.sum() > 20:
        gg = g[sel]
        lv = act[sel].astype(np.float32)
        print("P-only global corr %.3f" % np.corrcoef(gm[sel], lv)[0, 1])
        g0 = gg - gg.mean(axis=0, keepdims=True)
        l0 = lv - lv.mean()
        cm = (g0 * l0[:, None, None]).sum(axis=0) / (
            np.sqrt((g0 * g0).sum(axis=0) * (l0 * l0).sum()) + 1e-6)
        yy, xx = np.unravel_index(np.argmax(np.abs(cm)), cm.shape)
        print("P-only per-pixel corr max %.3f at y=%d x=%d" % (cm[yy, xx], yy, xx))
        np.save(os.path.join(d, args.name + "_corr_map.npy"), cm)
    for l in range(5):
        m = act == l
        if m.sum():
            print("  level %d n=%4d global mean %.2f std %.2f"
                  % (l, m.sum(), gm[m].mean(), gm[m].std()))

    own_mask = np.abs(cm) > 0.8 if cm is not None else np.zeros((120, 160), bool)
    own_mask = own_mask & sel.any()  # only if any valid P frames
    ref_path = os.path.join(d, args.roi_from + "_corr_map.npy")
    if os.path.exists(ref_path):
        ref_mask = np.abs(np.load(ref_path)) > 0.8
    else:
        print("WARNING: reference corr map missing, fixed ROI := own ROI")
        ref_mask = own_mask
    roi_b = g[:, own_mask].mean(axis=1).astype(np.float32) if own_mask.any() else None
    roi_fixed = g[:, ref_mask].mean(axis=1).astype(np.float32) if ref_mask.any() else None
    if own_mask.any():
        print("own ROI %d px, own roi_b mean %.2f" % (int(own_mask.sum()), roi_b.mean()))
    if ref_mask.any():
        print("fixed ROI %d px, roi_fixed mean %.2f" % (int(ref_mask.sum()), roi_fixed.mean()))

    np.savez(os.path.join(d, args.name + "_dataset.npz"),
             fts=fts, gm=gm, act=act, P=P,
             roi_own_mask=own_mask, roi_fixed_mask=ref_mask,
             roi_b=(roi_b if roi_b is not None else np.full(len(fts), np.nan, np.float32)),
             roi_fixed=(roi_fixed if roi_fixed is not None else np.full(len(fts), np.nan, np.float32)))
    print("saved", os.path.join(d, args.name + "_dataset.npz"))


if __name__ == "__main__":
    main()
