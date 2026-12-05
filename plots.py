"""
Figures and tables rebuilt from the SAME saved predictions as the metrics
(Reviewer 3 points 8-9, Reviewer 6 points 1, 2, 6, 13).

Writes to --out_dir:
  confusion_<feature>_<model>_seed<k>.png/.csv  confusion matrix of ONE named run;
        the accuracy / macro-F1 recomputed from the matrix are printed next to
        the values stored for that run, so figure and table cannot disagree
  learning_curves_<feature>_<model>.png         train vs validation loss/accuracy
  per_class_<feature>_<model>.csv               precision / recall / F1 / support
        (mean over runs) per instrument
  class_sizes.png                               source files and 1-s segments per
        class actually used (needs features/dataset_stats.json)
  accuracy_vs_cost.png                          accuracy vs training time per epoch

Usage:
  python plots.py --results results.json --feature_dir features --preds_dir preds
  python plots.py --key mel_resnet50 --seed 0
"""
import os
import csv
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score


def best_key(res):
    return max(res, key=lambda k: res[k]["summary"]["accuracy"]["mean"])


def class_names_of(feature_dir, feature):
    d = np.load(os.path.join(feature_dir, f"{feature}.npz"), allow_pickle=True)
    return [str(c) for c in d["class_names"]]


def confusion_figure(res, key, seed, feature_dir, preds_dir, out_dir):
    v = res[key]
    names = class_names_of(feature_dir, v["feature"])
    p = np.load(os.path.join(preds_dir, f"{key}_seed{seed}.npz"))
    yt, yp = p["y_true"], p["y_pred"]
    labels = list(range(len(names)))
    cm = confusion_matrix(yt, yp, labels=labels)
    acc = np.trace(cm) / cm.sum()
    mf1 = f1_score(yt, yp, average="macro", labels=labels, zero_division=0)
    stored = next(r for r in v["runs"] if r["seed"] == seed)
    print(f"[{key} seed {seed}] from matrix: acc={acc:.4f} macroF1={mf1:.4f} | "
          f"stored: acc={stored['accuracy']:.4f} macroF1={stored['macro_f1']:.4f} | "
          f"errors={cm.sum() - np.trace(cm)} of {cm.sum()} test segments")

    base = os.path.join(out_dir, f"confusion_{key}_seed{seed}")
    with open(base + ".csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([""] + names)
        for n, row in zip(names, cm):
            w.writerow([n] + list(row))

    fig, ax = plt.subplots(figsize=(9, 8), dpi=200)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(labels, names, rotation=90, fontsize=8)
    ax.set_yticks(labels, names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{key}, seed {seed}  (acc {acc:.3f}, macro-F1 {mf1:.3f})", fontsize=10)
    for i in labels:
        for j in labels:
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(base + ".png")
    plt.close(fig)


def learning_curves(res, key, out_dir):
    runs = res[key]["runs"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), dpi=200)
    for r in runs:
        h = r["history"]
        ax[0].plot(h["loss"], color="tab:blue", alpha=0.3, lw=1)
        ax[0].plot(h["val_loss"], color="tab:orange", alpha=0.3, lw=1)
        ax[1].plot(h["accuracy"], color="tab:blue", alpha=0.3, lw=1)
        ax[1].plot(h["val_accuracy"], color="tab:orange", alpha=0.3, lw=1)
    for a, t in zip(ax, ("Loss", "Accuracy")):
        a.set_xlabel("Epoch")
        a.set_ylabel(t)
        a.grid(alpha=0.3)
    ax[0].plot([], color="tab:blue", label="train")
    ax[0].plot([], color="tab:orange", label="validation")
    ax[0].legend()
    ax[0].set_yscale("log")
    fig.suptitle(f"Learning curves, {key} ({len(runs)} runs)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"learning_curves_{key}.png"))
    plt.close(fig)


def per_class_table(res, key, feature_dir, out_dir):
    v = res[key]
    names = class_names_of(feature_dir, v["feature"])
    pc = [r["per_class"] for r in v["runs"]]
    rows = []
    for i, n in enumerate(names):
        rows.append([n] + [float(np.mean([p[m][i] for p in pc]))
                           for m in ("precision", "recall", "f1", "support")])
    with open(os.path.join(out_dir, f"per_class_{key}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["instrument", "precision", "recall", "f1", "mean_test_segments"])
        w.writerows(rows)


def class_sizes(stats_path, out_dir):
    with open(stats_path) as fh:
        st = json.load(fh)["per_class"]
    names = list(st)
    files = [st[n]["files"] for n in names]
    segs = [st[n]["segments"] for n in names]
    print(f"segments per class: min={min(segs)} max={max(segs)} "
          f"imbalance ratio={max(segs) / max(1, min(segs)):.1f}:1 | "
          f"total segments={sum(segs)}, source files={sum(files)}")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), dpi=200, sharey=False)
    ax[0].bar(names, files, color="tab:green")
    ax[0].set_title("Source files per class (after removing < 1 s)")
    ax[1].bar(names, segs, color="tab:purple")
    ax[1].set_title("1-s segments per class (classified data)")
    for a in ax:
        a.tick_params(axis="x", rotation=90, labelsize=8)
        a.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "class_sizes.png"))
    plt.close(fig)


def accuracy_vs_cost(res, out_dir):
    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=200)
    marks = {"mfcc": "o", "cqt": "s", "mel": "^"}
    for key, v in res.items():
        s = v["summary"]
        ax.errorbar(s["sec_per_epoch"]["mean"], s["accuracy"]["mean"],
                    yerr=s["accuracy"]["ci95"], fmt=marks.get(v["feature"], "o"),
                    color="tab:blue", capsize=2, ms=5)
        ax.annotate(v["model"].replace("resnet", "R"),
                    (s["sec_per_epoch"]["mean"], s["accuracy"]["mean"]),
                    textcoords="offset points", xytext=(4, 4), fontsize=7)
    for f, m in marks.items():
        ax.plot([], [], m, color="tab:blue", label=f)
    ax.set_xlabel("Training time per epoch (s)")
    ax.set_ylabel("Test accuracy (mean, 95% CI)")
    ax.grid(alpha=0.3)
    ax.legend(title="feature")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "accuracy_vs_cost.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results.json")
    ap.add_argument("--feature_dir", default="features")
    ap.add_argument("--preds_dir", default="preds")
    ap.add_argument("--out_dir", default="figures")
    ap.add_argument("--key", default=None, help="e.g. mel_resnet50 (default: best)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    with open(a.results) as fh:
        res = json.load(fh)
    key = a.key or best_key(res)
    print("using", key)

    confusion_figure(res, key, a.seed, a.feature_dir, a.preds_dir, a.out_dir)
    learning_curves(res, key, a.out_dir)
    per_class_table(res, key, a.feature_dir, a.out_dir)
    accuracy_vs_cost(res, a.out_dir)
    sp = os.path.join(a.feature_dir, "dataset_stats.json")
    if os.path.exists(sp):
        class_sizes(sp, a.out_dir)
    print("written to", a.out_dir)


if __name__ == "__main__":
    main()
