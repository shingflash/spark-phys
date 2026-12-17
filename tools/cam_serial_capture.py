# -*- coding: utf-8 -*-
"""Synchronised capture: board serial stream + webcam (manual exposure, fixed view).

The board (firmware/main.c) streams one ASCII line per 250 ms while it is in the
self-excitation phase:  P,<board_ms>,<level 0..4>
and S,<board_ms>,<state> while it cycles the LED matrix states.

Outputs (in --data-dir):
  <name>_frames.npy  (N,120,160,3 uint8)   RGB, downscaled
  <name>_fts.npy     (N,)  PC arrival time of each frame
  <name>_serial.txt  "<pc_time>\\t<raw line>" per serial line
  <name>_meta.json   capture metadata
  <name>_corr_map.npy  per-pixel corr between brightness and LED level (P blocks)
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time

import numpy as np
import cv2
import serial

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--secs", type=float, default=125.0)
    ap.add_argument("--name", default="selfex_cam")
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--exposure", type=float, default=-6.0,
                    help="manual exposure value (CV_CAP_PROP_EXPOSURE); try -5..-7")
    args = ap.parse_args()
    os.makedirs(args.data_dir, exist_ok=True)
    base = os.path.join(args.data_dir, args.name)

    lines = []

    def reader():
        try:
            s = serial.Serial(args.port, args.baud, timeout=0.05)
        except Exception as e:  # noqa: BLE001 - report and continue with frames only
            lines.append((time.time(), "ERR " + str(e)))
            return
        t_end = time.time() + args.secs + 3
        buf = b""
        while time.time() < t_end:
            d = s.read(4096)
            if d:
                now = time.time()
                buf += d
                while b"\n" in buf:
                    ln, buf = buf.split(b"\n", 1)
                    lines.append((now, ln.decode("utf-8", "replace").strip()))
        s.close()

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    time.sleep(0.2)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_MSMF)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.0)
    cap.set(cv2.CAP_PROP_EXPOSURE, args.exposure)
    cap.set(cv2.CAP_PROP_AUTO_WB, 0.0)
    print("auto_exp", cap.get(cv2.CAP_PROP_AUTO_EXPOSURE),
          "exposure", cap.get(cv2.CAP_PROP_EXPOSURE),
          "gain", cap.get(cv2.CAP_PROP_GAIN))
    if not cap.isOpened():
        print("cam failed")
        raise SystemExit(1)

    frames, fts = [], []
    t0 = time.time()
    while time.time() - t0 < args.secs:
        ok, f = cap.read()
        if not ok:
            continue
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        small = cv2.resize(rgb, (160, 120), interpolation=cv2.INTER_AREA)
        frames.append(small)
        fts.append(time.time())
    cap.release()
    th.join(timeout=3)

    frames = np.stack(frames)
    np.save(base + "_frames.npy", frames)
    np.save(base + "_fts.npy", np.array(fts))
    with open(base + "_serial.txt", "w", encoding="utf-8") as fh:
        for a, rest in lines:
            fh.write("%.6f\t%s\n" % (a, rest))
    meta = {"secs": args.secs, "frames": int(len(frames)),
            "t_start": float(fts[0]) if fts else None,
            "t_end": float(fts[-1]) if fts else None,
            "fps": float(len(frames) / (fts[-1] - fts[0])) if len(frames) > 1 else None,
            "port": args.port, "baud": args.baud,
            "camera": args.camera, "exposure": args.exposure}
    with open(base + "_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    g = frames.astype(np.float32).mean(axis=3)
    gm = g.mean(axis=(1, 2))
    print("done frames", len(frames), "%.1fs" % (fts[-1] - fts[0]),
          "fps %.1f" % (len(frames) / (fts[-1] - fts[0])))
    print("global brightness mean %.1f std %.2f min %.1f max %.1f"
          % (gm.mean(), gm.std(), gm.min(), gm.max()))
    kinds = {}
    for _, l in lines:
        k = l.split(",")[0] if l else ""
        kinds[k] = kinds.get(k, 0) + 1
    print("serial kinds", kinds)
    p = [(t, float(l.split(",")[1]), int(l.split(",")[2]))
         for t, l in lines if l.startswith("P,") and len(l.split(",")) == 3]
    print("P lines", len(p))
    if not p:
        return
    print("P level histogram", np.bincount([x[2] for x in p], minlength=5).tolist())
    bt = np.array([x[1] for x in p])
    pt = np.array([x[0] for x in p])
    a = np.polyfit(bt, pt, 1)
    print("board->pc slope %.6f (1.0 ok) offset %.3f" % (a[0], a[1]))
    lv = np.full(len(fts), -1)
    for i, ft in enumerate(fts):
        k = np.searchsorted(pt, ft) - 1
        if 0 <= k < len(p):
            lv[i] = p[k][2]
    valid = lv >= 0
    lvv = lv[valid].astype(np.float32)
    gg = g[valid]
    c = np.corrcoef(gm[valid], lvv)[0, 1]
    g0 = gg - gg.mean(axis=0, keepdims=True)
    l0 = lvv - lvv.mean()
    corr_map = (g0 * l0[:, None, None]).sum(axis=0) / (
        np.sqrt((g0 * g0).sum(axis=0) * (l0 * l0).sum()) + 1e-6)
    yy, xx = np.unravel_index(np.argmax(np.abs(corr_map)), corr_map.shape)
    print("valid frames %d; global corr %.3f; per-pixel corr max %.3f at y=%d x=%d"
          % (int(valid.sum()), c, corr_map[yy, xx], yy, xx))
    np.save(base + "_corr_map.npy", corr_map)


if __name__ == "__main__":
    main()
