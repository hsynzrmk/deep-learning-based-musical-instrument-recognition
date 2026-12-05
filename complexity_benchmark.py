"""
Computational-cost analysis (Reviewer 3 point 7, reviewer note on Big-O).

Part 1  Model cost for each model x feature input size: parameters
        (trainable) and buffers, FLOPs / MACs (batch 1, forward), peak GPU
        memory of one training step (batch 64), inference latency (batch 1)
        and throughput (batch 64).
Part 2  Feature-extraction cost: wall-clock time of MFCC / CQT / Mel vs signal
        duration, with a log-log fit  t ~ c * L^alpha  as an empirical check of
        the theoretical O(.) growth.

Usage:  python complexity_benchmark.py --out_dir complexity
"""
import os
import csv
import time
import argparse
import numpy as np
import torch
import torch.nn as nn

from models import build_model, count_params
from feature_extraction import EXTRACTORS, SR

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INPUT_SHAPES = {"mfcc": (32, 44), "cqt": (84, 44), "mel": (128, 44)}   # (H, W)
MODELS = ["resnet18", "resnet34", "resnet50", "resnet101", "resnet152",
          "plain_cnn", "vgg16"]


def _sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def get_flops(model, shape):
    """Forward FLOPs for one sample (MACs = FLOPs / 2). None if unavailable."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        model.eval()
        x = torch.randn(1, 1, *shape, device=DEVICE)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(x)
        return int(fc.get_total_flops())
    except Exception as e:
        print("  FLOPs unavailable:", e)
        return None


def peak_train_mem_mb(model, shape, batch=64):
    if DEVICE.type != "cuda":
        return float("nan")
    try:
        model.train()
        opt = torch.optim.Adam(model.parameters())
        x = torch.randn(batch, 1, *shape, device=DEVICE)
        y = torch.randint(0, 20, (batch,), device=DEVICE)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        _sync()
        return torch.cuda.max_memory_allocated() / 2 ** 20
    except RuntimeError as e:                        # out of memory
        print("  memory test failed:", str(e)[:80])
        torch.cuda.empty_cache()
        return float("nan")


@torch.no_grad()
def timeit(fn, n):
    fn()                                              # warm-up
    _sync()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    _sync()
    return (time.perf_counter() - t0) / n


def model_costs(out_dir):
    rows = []
    for feat, shape in INPUT_SHAPES.items():
        for name in MODELS:
            m = build_model(name, 20).to(DEVICE)
            trainable = count_params(m)
            buffers = sum(b.numel() for b in m.buffers())
            flops = get_flops(m, shape)
            m.eval()
            x1 = torch.randn(1, 1, *shape, device=DEVICE)
            xb = torch.randn(64, 1, *shape, device=DEVICE)
            lat_ms = 1000 * timeit(lambda: m(x1), 50)
            thr = 64 / timeit(lambda: m(xb), 20)
            mem = peak_train_mem_mb(m, shape)
            rows.append([feat, name, f"1x{shape[0]}x{shape[1]}", trainable, buffers,
                         flops, None if flops is None else flops // 2,
                         lat_ms, thr, mem])
            print(f"{feat:5s} {name:10s} params={trainable:,} FLOPs={flops} "
                  f"lat={lat_ms:.1f}ms thr={thr:.0f}/s mem={mem:.0f}MB")
            del m, x1, xb
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
    with open(os.path.join(out_dir, "model_costs.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["feature", "model", "input_shape", "params_trainable",
                    "buffers", "flops_fwd", "macs_fwd", "latency_ms_batch1",
                    "throughput_samples_per_s_batch64",
                    "peak_gpu_mb_train_step_batch64"])
        w.writerows(rows)


def feature_scaling(out_dir, durations=(1, 2, 4, 8, 16, 32), repeats=5):
    rng = np.random.RandomState(0)
    rows, fits = [], []
    for feat, fn in EXTRACTORS.items():
        ts = []
        for dur in durations:
            y = (rng.randn(int(SR * dur)) * 0.1).astype("float32")
            fn(y)                                     # warm-up
            t0 = time.perf_counter()
            for _ in range(repeats):
                fn(y)
            t = (time.perf_counter() - t0) / repeats
            ts.append(t)
            rows.append([feat, dur, 1000 * t])
        alpha, logc = np.polyfit(np.log(durations), np.log(ts), 1)
        fits.append([feat, alpha, float(np.exp(logc))])
        print(f"{feat:5s} time ~ L^{alpha:.2f}   "
              f"({', '.join(f'{1000 * t:.1f}ms' for t in ts)})")
    with open(os.path.join(out_dir, "feature_time_vs_duration.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["feature", "duration_s", "time_ms"])
        w.writerows(rows)
    with open(os.path.join(out_dir, "feature_time_loglog_fit.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["feature", "exponent_alpha", "coef_c_seconds"])
        w.writerows(fits)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="complexity")
    ap.add_argument("--skip_models", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    print(f"device: {DEVICE}")
    print("== feature extraction scaling ==")
    feature_scaling(a.out_dir)
    if not a.skip_models:
        print("== model costs ==")
        model_costs(a.out_dir)
