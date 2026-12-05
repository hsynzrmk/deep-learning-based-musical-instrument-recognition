"""
Train / evaluate models on cached features (revised protocol, PyTorch).

Protocol
--------
* RECORDING-LEVEL split: train/val/test are made from source files, so no
  segment of a test recording is ever seen in training (splits.py).
  Default: ~70% train / ~10% val / ~20% test of the files of every class.
* The VALIDATION set drives EarlyStopping + ReduceLROnPlateau; the TEST set
  is used only once, after training, for the reported metrics.
* Normalisation mean is computed on the training partition only.
* Models are trained from scratch; Adam, initial LR --lr (1e-3), cross-entropy,
  batch 64, <=100 epochs, ReduceLROnPlateau(factor 0.1, patience 5 epochs,
  min_delta 1e-4), EarlyStopping(patience 10, best weights restored), no extra
  regularisation.
* Seed i (0..runs-1) fixes the split AND the weight initialisation / batch
  order, so every model/feature sees the SAME splits -> paired statistics
  (stats_analysis.py). What is randomised between repetitions: the assignment
  of source files to train/val/test, the initial weights, the batch order.
* Saved for each run: all metrics, per-class precision/recall/F1/support,
  learning curves, training time, inference latency, peak GPU memory, and the
  test predictions (preds/*.npz) from which confusion matrices are rebuilt.
* Micro-F1 is NOT reported: for single-label multi-class problems it equals
  accuracy. AUC = one-vs-rest, macro-averaged over the classes.

Usage
-----
  python train.py --features mfcc cqt mel --depths 18 34 50 101 152 --runs 20
  python train.py --features mel --depths 18 50 --baselines plain_cnn vgg16 --runs 5
  # equalise the input resolution of the three features (Reviewer 6, pt 9):
  python train.py --features mfcc cqt mel --resize 64 44 --out results_64x44.json
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # reproducible cuBLAS
import sys
import json
import time
import copy
import gc
import random
import argparse
import platform
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import sklearn
import librosa
from scipy import stats as sps
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             precision_recall_fscore_support)

from feature_extraction import load_cached
from models import build_model, count_params
from splits import grouped_stratified_split

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def to_tensor(X, mean):
    """(N,H,W) numpy -> (N,1,H,W) float tensor on DEVICE, mean-subtracted."""
    return torch.from_numpy((X - mean)[:, None].astype(np.float32)).to(DEVICE)


@torch.no_grad()
def predict_logits(model, X, batch_size):
    model.eval()
    return torch.cat([model(X[i:i + batch_size])
                      for i in range(0, len(X), batch_size)])


def run_once(X, y, groups, n_classes, model_name, seed, args, preds_path):
    tr, va, te, split_stats = grouped_stratified_split(
        y, groups, seed, args.test_frac, args.val_frac)
    mean = float(X[tr].mean())                      # training statistics only
    Xtr, Xva, Xte = (to_tensor(X[i], mean) for i in (tr, va, te))
    ytr, yva, yte = (torch.from_numpy(y[i]).long().to(DEVICE) for i in (tr, va, te))

    set_seed(seed)
    model = build_model(model_name, n_classes).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Keras-style "patience=5" (reduce after 5 epochs w/o improvement)
    # corresponds to patience=4 in PyTorch (it reduces when bad_epochs > patience).
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.1, patience=4, threshold=1e-4,
        threshold_mode="abs")
    crit = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)

    hist = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    times, best, wait, best_state = [], float("inf"), 0, None
    n = len(Xtr)

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    _sync()
    t_start = time.perf_counter()
    for epoch in range(args.epochs):
        _sync()
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(n, generator=gen).to(DEVICE)
        loss_sum = torch.zeros((), device=DEVICE)
        correct = torch.zeros((), device=DEVICE)
        seen = 0
        for i in range(0, n, args.batch_size):
            idx = perm[i:i + args.batch_size]
            if len(idx) < 2:                          # BatchNorm needs > 1 sample
                continue
            opt.zero_grad(set_to_none=True)
            out = model(Xtr[idx])
            loss = crit(out, ytr[idx])
            loss.backward()
            opt.step()
            loss_sum += loss.detach() * len(idx)
            correct += (out.argmax(1) == ytr[idx]).sum()
            seen += len(idx)
        v_logits = predict_logits(model, Xva, args.batch_size)
        v_loss = crit(v_logits, yva).item()
        v_acc = (v_logits.argmax(1) == yva).float().mean().item()
        _sync()
        times.append(time.perf_counter() - t0)
        hist["loss"].append(loss_sum.item() / max(1, seen))
        hist["accuracy"].append(correct.item() / max(1, seen))
        hist["val_loss"].append(v_loss)
        hist["val_accuracy"].append(v_acc)

        sched.step(v_loss)
        if v_loss < best:                             # EarlyStopping(patience=10)
            best, wait = v_loss, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= 10:
                break
    _sync()
    total_train = time.perf_counter() - t_start
    peak_mb = (torch.cuda.max_memory_allocated() / 2 ** 20
               if DEVICE.type == "cuda" else float("nan"))
    if best_state is not None:
        model.load_state_dict(best_state)             # restore best weights

    # ---- final evaluation on the untouched test recordings ----
    predict_logits(model, Xte[:args.batch_size], args.batch_size)    # warm-up
    _sync()
    t0 = time.perf_counter()
    logits = predict_logits(model, Xte, args.batch_size)
    _sync()
    latency_ms = 1000 * (time.perf_counter() - t0) / len(Xte)
    prob = torch.softmax(logits.double(), 1).cpu().numpy()
    prob /= prob.sum(1, keepdims=True)
    pred = prob.argmax(1)
    y_true = yte.cpu().numpy()

    labels = list(range(n_classes))
    try:
        auc = roc_auc_score(y_true, prob, multi_class="ovr", average="macro",
                            labels=labels)
    except ValueError:
        auc = float("nan")
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, pred, labels=labels, zero_division=0)

    np.savez_compressed(preds_path, test_idx=te, y_true=y_true, y_pred=pred,
                        prob=prob.astype("float16"))
    result = {
        "seed": seed,
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", labels=labels,
                                   zero_division=0)),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted",
                                      labels=labels, zero_division=0)),
        "mean_auc": float(auc),
        "sec_per_epoch": float(np.mean(times)),
        "total_train_sec": float(total_train),
        "epochs_run": len(times),
        "inference_ms_per_sample": float(latency_ms),
        "peak_gpu_mb": float(peak_mb),
        "n_params": int(count_params(model)),
        "split": split_stats,
        "per_class": {"precision": p.tolist(), "recall": r.tolist(),
                      "f1": f1.tolist(), "support": sup.tolist()},
        "history": hist,
    }
    del model, opt, Xtr, Xva, Xte, best_state
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return result


SCALAR_KEYS = ["accuracy", "macro_f1", "weighted_f1", "mean_auc", "sec_per_epoch",
               "total_train_sec", "epochs_run", "inference_ms_per_sample",
               "peak_gpu_mb"]


def summarize(runs):
    out = {}
    for k in SCALAR_KEYS:
        v = np.array([r[k] for r in runs], dtype=float)
        n = int(np.sum(~np.isnan(v)))
        if n == 0:
            out[k] = {"mean": float("nan"), "std": float("nan"), "ci95": float("nan")}
            continue
        sd = float(np.nanstd(v, ddof=1)) if n > 1 else 0.0
        ci = float(sps.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else 0.0
        out[k] = {"mean": float(np.nanmean(v)), "std": sd, "ci95": ci}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature_dir", default="features")
    ap.add_argument("--features", nargs="+", default=["mfcc", "cqt", "mel"])
    ap.add_argument("--depths", nargs="+", type=int, default=[18, 34, 50, 101, 152])
    ap.add_argument("--baselines", nargs="*", default=[],
                    choices=["plain_cnn", "vgg16"], help="non-residual baselines")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--test_frac", type=float, default=0.2)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--resize", nargs=2, type=int, default=None,
                    metavar=("H", "W"), help="bilinear-resize all features to H x W")
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--preds_dir", default="preds")
    args = ap.parse_args()

    gpu = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "none"
    print(f"device: {DEVICE} ({gpu})")
    if DEVICE.type == "cuda":
        cap = torch.cuda.get_device_capability(0)
        arch = f"sm_{cap[0]}{cap[1]}"
        if arch not in torch.cuda.get_arch_list():
            print(f"WARNING: this PyTorch build has no kernels for {arch}; "
                  f"install a build with a newer CUDA (e.g. cu128).")
    else:
        print("WARNING: CUDA not available, training on CPU (very slow).")

    os.makedirs(args.preds_dir, exist_ok=True)
    model_names = [f"resnet{d}" for d in args.depths] + list(args.baselines)

    results = {}
    if os.path.exists(args.out):                      # resume
        with open(args.out) as fh:
            results = json.load(fh)
        print(f"resuming, {len(results)} configurations already done")

    cfg_path = os.path.splitext(args.out)[0] + "_config.json"
    config = {
        "args": vars(args),
        "versions": {"python": sys.version, "platform": platform.platform(),
                     "torch": torch.__version__, "torchvision": torchvision.__version__,
                     "cuda": torch.version.cuda,
                     "cudnn": torch.backends.cudnn.version(),
                     "numpy": np.__version__, "librosa": librosa.__version__,
                     "sklearn": sklearn.__version__},
        "gpu": gpu,
        "pretrained": False,
        "regularization": "none (BatchNorm only)",
        "optimizer": {"name": "Adam", "lr": args.lr, "betas": [0.9, 0.999]},
        "loss": "cross-entropy (softmax)",
        "callbacks": {"ReduceLROnPlateau": {"monitor": "val_loss", "factor": 0.1,
                                            "patience_epochs": 5, "min_delta": 1e-4},
                      "EarlyStopping": {"monitor": "val_loss", "patience": 10,
                                        "restore_best_weights": True}},
        "normalisation": "channel mean of the TRAINING partition subtracted; "
                         "2-D feature repeated to 3 channels",
        "split": {"level": "source recording (stratified per class)",
                  "test_frac": args.test_frac, "val_frac": args.val_frac,
                  "seed_controls": "file-to-partition assignment, weight init, "
                                   "batch order"},
        "resize": (None if not args.resize else
                   {"size": args.resize, "method": "bilinear, align_corners=False"}),
    }

    for feat in args.features:
        d = load_cached(os.path.join(args.feature_dir, f"{feat}.npz"))
        X, y, groups = d["X"], d["y"], d["groups"]
        n_classes = len(d["class_names"])
        native = list(X.shape[1:])
        if args.resize:
            t = torch.from_numpy(X)[:, None]
            X = F.interpolate(t, size=tuple(args.resize), mode="bilinear",
                              align_corners=False)[:, 0].numpy()
        config.setdefault("native_feature_shape", {})[feat] = native
        config.setdefault("network_input_shape", {})[feat] = [3] + list(X.shape[1:])
        config["n_segments"] = int(len(y))
        config["n_source_files"] = int(len(np.unique(groups)))

        for name in model_names:
            key = f"{feat}_{name}"
            if key in results:
                continue
            runs = []
            for seed in range(args.runs):
                pp = os.path.join(args.preds_dir, f"{key}_seed{seed}.npz")
                runs.append(run_once(X, y, groups, n_classes, name, seed, args, pp))
                r = runs[-1]
                print(f"  {key} seed {seed}: acc {r['accuracy']:.4f} "
                      f"macroF1 {r['macro_f1']:.4f} ({r['epochs_run']} ep)", flush=True)
            summ = summarize(runs)
            results[key] = {"feature": feat, "model": name, "runs": runs,
                            "summary": summ}
            print(f"[{feat} | {name}] acc {summ['accuracy']['mean']:.3f}"
                  f"±{summ['accuracy']['std']:.3f} "
                  f"(95% CI ±{summ['accuracy']['ci95']:.3f})  "
                  f"macroF1 {summ['macro_f1']['mean']:.3f}  "
                  f"AUC {summ['mean_auc']['mean']:.3f}  "
                  f"{summ['sec_per_epoch']['mean']:.1f}s/epoch", flush=True)
            with open(args.out, "w") as fh:
                json.dump(results, fh)
            with open(cfg_path, "w") as fh:
                json.dump(config, fh, indent=2)


if __name__ == "__main__":
    main()
