# -*- coding: utf-8 -*-
"""Plot the LED-level -> camera-brightness loop and model comparison."""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results_camera"))
    args = ap.parse_args()
    OUT = args.out_dir
    M = json.load(open(os.path.join(OUT, "metrics.json"), encoding="utf-8"))

    names = ["persistence", "ridge_action_best", "tcn_action", "tcn_noaction"]
    labels = ["persistence", "ridge (action)", "TCN (action)", "TCN (no action)"]
    mse = [M["models"][n]["mse"] if "mse" in M["models"][n] else M["models"][n]["mse_mean"]
           for n in names]
    r2 = [M["models"][n]["r2"] if "r2" in M["models"][n] else M["models"][n]["r2_seed0"]
          for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    ax = axes[0]
    x = np.arange(len(names))
    bars = ax.bar(x, mse, color=["#999999", "#4c9f70", "#2f6fb0", "#b03a2e"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15)
    ax.set_ylabel("test MSE (normalized brightness)")
    ax.set_title("0.5 s-ahead brightness prediction")
    for b, v, rr in zip(bars, mse, r2):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, "R²=%.2f" % rr, ha="center", fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    p = os.path.join(OUT, "tcn_test_pred.npz")
    if os.path.exists(p):
        z = np.load(p)
        i0 = z["i0"]
        yt = z["y_true"][:, 0]
        yp = z["y_pred"][:, 0]
        ax = axes[1]
        t = i0 / 30.0
        ax.plot(t, yt, color="0.75", lw=1.0, label="measured")
        ax.plot(t, yp, color="#2f6fb0", lw=1.0, label="TCN (action) 1st frame")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("brightness (norm.)")
        ax.set_title("Held-out segment: measured vs predicted")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "model_comparison.png"), dpi=140)
    fig.savefig(os.path.join(OUT, "model_comparison.svg"))
    print("saved model_comparison.png/svg")


if __name__ == "__main__":
    main()
