"""
Recording-level (grouped) train / validation / test split.

All 1-s segments cut from one source file share a group id and therefore land
in the SAME partition, which removes the leakage the reviewers asked about.
Splitting is stratified per class (files of every class are shuffled and
allocated to test / validation / train) and is fully determined by `seed`.
The validation set is only used by the callbacks (EarlyStopping,
ReduceLROnPlateau); the test set is only used for the final evaluation.
"""
import numpy as np


def grouped_stratified_split(y, groups, seed, test_frac=0.2, val_frac=0.1):
    rng = np.random.RandomState(seed)
    te_files, va_files = [], []
    for c in np.unique(y):
        files = np.unique(groups[y == c])
        rng.shuffle(files)
        n = len(files)
        if n >= 3:
            n_te = max(1, int(round(n * test_frac)))
            n_va = max(1, int(round(n * val_frac)))
            while n_te + n_va >= n:              # keep >= 1 training file
                if n_te > 1:
                    n_te -= 1
                else:
                    n_va -= 1
        elif n == 2:
            n_te, n_va = 1, 0
        else:
            n_te, n_va = 0, 0
        te_files += list(files[:n_te])
        va_files += list(files[n_te:n_te + n_va])

    is_te = np.isin(groups, te_files)
    is_va = np.isin(groups, va_files)
    is_tr = ~(is_te | is_va)
    tr, va, te = np.where(is_tr)[0], np.where(is_va)[0], np.where(is_te)[0]

    assert not (set(groups[tr]) & set(groups[te]))
    assert not (set(groups[tr]) & set(groups[va]))
    assert not (set(groups[va]) & set(groups[te]))

    stats = {name: {"segments": int(len(idx)),
                    "source_files": int(len(np.unique(groups[idx])))}
             for name, idx in (("train", tr), ("val", va), ("test", te))}
    return tr, va, te, stats
