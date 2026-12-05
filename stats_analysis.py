"""
Statistical analysis of train.py results (Reviewers 1, 3, 6).

Runs with the same seed use the same recording-level split for every
model/feature, so the comparisons are PAIRED over seeds.

For the chosen metric it prints / writes (CSV):
  1. mean, std (ddof=1) and 95% t-confidence interval per feature x model
  2. Friedman test across models (per feature) and across features (per model)
  3. pairwise Wilcoxon signed-rank tests, Holm-corrected, for both families
  4. mean train-minus-validation accuracy gap (overfitting evidence, from the
     learning curves) per feature x model

Usage:
  python stats_analysis.py --results results.json --metric accuracy --out_dir stats
"""
import os
import csv
import json
import itertools
import argparse
import numpy as np
from scipy import stats as sps


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def pairwise(groups_dict, metric_name):
    names = list(groups_dict)
    rows, raw = [], []
    for a, b in itertools.combinations(names, 2):
        x, y = np.array(groups_dict[a]), np.array(groups_dict[b])
        n = min(len(x), len(y))
        x, y = x[:n], y[:n]
        try:
            p = sps.wilcoxon(x, y).pvalue
        except ValueError:                       # identical samples
            p = 1.0
        raw.append(p)
        rows.append([a, b, float(np.mean(x - y)), p])
    adj = holm(raw) if raw else []
    return [r + [float(q)] for r, q in zip(rows, adj)]


def friedman(groups_dict):
    names = list(groups_dict)
    if len(names) < 3:
        return float("nan"), float("nan")
    n = min(len(v) for v in groups_dict.values())
    arrs = [np.array(groups_dict[k][:n]) for k in names]
    try:
        s = sps.friedmanchisquare(*arrs)
        return float(s.statistic), float(s.pvalue)
    except ValueError:
        return float("nan"), float("nan")


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", default=["results.json"])
    ap.add_argument("--metric", default="accuracy",
                    choices=["accuracy", "macro_f1", "weighted_f1", "mean_auc"])
    ap.add_argument("--out_dir", default="stats")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    res = {}
    for p in args.results:
        with open(p) as fh:
            res.update(json.load(fh))

    # data[feature][model] = list of per-seed values (ordered by seed)
    data, gaps = {}, {}
    for key, v in res.items():
        runs = sorted(v["runs"], key=lambda r: r["seed"])
        data.setdefault(v["feature"], {})[v["model"]] = [r[args.metric] for r in runs]
        g = []
        for r in runs:
            h = r["history"]
            g.append(h["accuracy"][-1] - h["val_accuracy"][-1])
        gaps.setdefault(v["feature"], {})[v["model"]] = float(np.mean(g))

    # 1. descriptive
    rows = []
    for f, md in data.items():
        for m, vals in md.items():
            vals = np.array(vals)
            n = len(vals)
            sd = vals.std(ddof=1) if n > 1 else 0.0
            ci = sps.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else 0.0
            rows.append([f, m, n, vals.mean(), sd, vals.mean() - ci, vals.mean() + ci])
            print(f"{f:5s} {m:10s} n={n:2d} {args.metric}={vals.mean():.4f} "
                  f"±{sd:.4f}  95%CI [{vals.mean() - ci:.4f}, {vals.mean() + ci:.4f}]")
    write_csv(os.path.join(args.out_dir, "descriptive.csv"),
              ["feature", "model", "n_runs", "mean", "std", "ci95_low", "ci95_high"], rows)

    # 2-3. models within each feature
    fr_rows, pw_rows = [], []
    for f, md in data.items():
        s, p = friedman(md)
        fr_rows.append(["models_within_feature", f, s, p])
        print(f"\nFriedman across models | feature={f}: chi2={s:.3f}, p={p:.4g}")
        for a, b, d, praw, padj in pairwise(md, args.metric):
            pw_rows.append(["model_vs_model", f, a, b, d, praw, padj])
            print(f"   {a:10s} vs {b:10s} diff={d:+.4f}  p={praw:.4g}  Holm p={padj:.4g}")

    # features within each model
    models = sorted({m for md in data.values() for m in md})
    for m in models:
        fd = {f: data[f][m] for f in data if m in data[f]}
        if len(fd) < 2:
            continue
        s, p = friedman(fd)
        fr_rows.append(["features_within_model", m, s, p])
        print(f"\nFriedman across features | model={m}: chi2={s:.3f}, p={p:.4g}")
        for a, b, d, praw, padj in pairwise(fd, args.metric):
            pw_rows.append(["feature_vs_feature", m, a, b, d, praw, padj])
            print(f"   {a:5s} vs {b:5s} diff={d:+.4f}  p={praw:.4g}  Holm p={padj:.4g}")

    write_csv(os.path.join(args.out_dir, "friedman.csv"),
              ["family", "stratum", "chi2", "p"], fr_rows)
    write_csv(os.path.join(args.out_dir, "pairwise_wilcoxon_holm.csv"),
              ["family", "stratum", "A", "B", "mean_diff_A_minus_B", "p_raw", "p_holm"],
              pw_rows)

    # 4. overfitting gap
    gap_rows = [[f, m, g] for f, md in gaps.items() for m, g in md.items()]
    write_csv(os.path.join(args.out_dir, "train_val_accuracy_gap.csv"),
              ["feature", "model", "mean_train_minus_val_accuracy_at_stop"], gap_rows)
    print("\nMean (train acc - val acc) at the stopping epoch:")
    for f, m, g in gap_rows:
        print(f"   {f:5s} {m:10s} {g:+.4f}")

    # 5. performance-vs-cost table (Reviewer 3, point 7)
    cost_rows = []
    for key, v in res.items():
        sm = v["summary"]
        cost_rows.append([v["feature"], v["model"], v["runs"][0]["n_params"],
                          sm[args.metric]["mean"], sm["sec_per_epoch"]["mean"],
                          sm["total_train_sec"]["mean"], sm["epochs_run"]["mean"],
                          sm["inference_ms_per_sample"]["mean"],
                          sm["peak_gpu_mb"]["mean"]])
    write_csv(os.path.join(args.out_dir, "performance_vs_cost.csv"),
              ["feature", "model", "trainable_params", f"mean_{args.metric}",
               "sec_per_epoch", "total_train_sec", "epochs_run",
               "inference_ms_per_sample", "peak_gpu_mb_train"], cost_rows)
    print(f"\nCSV files written to {args.out_dir}/")


if __name__ == "__main__":
    main()
