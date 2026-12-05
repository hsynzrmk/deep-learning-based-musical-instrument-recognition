"""
Feature extraction (MFCC, CQT, Mel Spectrogram) for the Philharmonia dataset.

Changes made in response to the reviewers
-----------------------------------------
* Every 1-s segment keeps the id of the SOURCE FILE it was cut from
  (`groups`), so train/val/test splits can be made at recording level
  (see splits.py). Reviewers 1, 3, 4, 6.
* All CQT parameters are explicit (n_bins, bins_per_octave, fmin). Reviewers 3, 6.
* Native feature shapes, per-feature extraction time and dataset statistics
  (files retained/discarded, segments per class) are written to disk.
  Reviewers 3, 6.
* Audio is read once and all requested features are computed from it.

Expected dataset layout:
    data_dir/<instrument_name>/<audio files: wav/mp3/ogg/flac/m4a>

Native shapes for 1 s @ 22050 Hz, hop 512:
    MFCC (32, 44)   CQT (84, 44)   Mel (128, 44)
"""
import os
import json
import time
import argparse
import numpy as np
import librosa
from tqdm import tqdm

# ---- fixed parameters (all reported in the paper / revision) ----------------
SR = 22050
SEGMENT_SEC = 1.0
HOP_LENGTH = 512
N_FFT = 2048
N_MELS = 128
N_MFCC = 32
CQT_N_BINS = 84                                  # librosa default (7 octaves)
CQT_BINS_PER_OCTAVE = 12                         # librosa default
CQT_FMIN = float(librosa.note_to_hz("C1"))       # 32.70 Hz, librosa default
RES_TYPE = "polyphase"   # resampling w/o soxr (avoids "DLL load failed ... soxr_ext")
MEL_HTK = False   # False = librosa default (Slaney). True = Eq. (3) of the paper
AUDIO_EXT = (".wav", ".mp3", ".ogg", ".flac", ".m4a")
FEATURES = ("mfcc", "cqt", "mel")


def split_into_segments(y, sr=SR, segment_sec=SEGMENT_SEC):
    """Consecutive non-overlapping 1-s segments; files < 1 s give an empty list."""
    seg_len = int(sr * segment_sec)
    n = len(y) // seg_len
    return [y[i * seg_len:(i + 1) * seg_len] for i in range(n)]


def extract_mfcc(y, sr=SR):
    return librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT,
                                hop_length=HOP_LENGTH, n_mels=N_MELS, htk=MEL_HTK)


def extract_cqt(y, sr=SR):
    cqt = np.abs(librosa.cqt(y, sr=sr, hop_length=HOP_LENGTH, fmin=CQT_FMIN,
                             n_bins=CQT_N_BINS,
                             bins_per_octave=CQT_BINS_PER_OCTAVE))
    return librosa.amplitude_to_db(cqt, ref=np.max)


def extract_mel(y, sr=SR):
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT,
                                         hop_length=HOP_LENGTH, n_mels=N_MELS,
                                         fmin=0.0, fmax=None, htk=MEL_HTK)
    return librosa.power_to_db(mel, ref=np.max)


EXTRACTORS = {"mfcc": extract_mfcc, "cqt": extract_cqt, "mel": extract_mel}


def build_datasets(data_dir, features=FEATURES, out_dir=None):
    for f in features:
        if f not in EXTRACTORS:
            raise ValueError(f"feature must be one of {FEATURES}")
    class_names = sorted(d for d in os.listdir(data_dir)
                         if os.path.isdir(os.path.join(data_dir, d)))
    store = {f: [] for f in features}
    seconds = {f: 0.0 for f in features}
    y, groups, seg_idx, file_names = [], [], [], []
    n_files_total, n_files_discarded = 0, 0
    gid = 0

    for label, cls in enumerate(class_names):
        cls_dir = os.path.join(data_dir, cls)
        files = sorted(f for f in os.listdir(cls_dir) if f.lower().endswith(AUDIO_EXT))
        for fname in tqdm(files, desc=cls, leave=False):
            n_files_total += 1
            try:
                audio, _ = librosa.load(os.path.join(cls_dir, fname), sr=SR, mono=True,
                                     res_type=RES_TYPE)
            except Exception as e:
                print(f"skip {fname}: {e}")
                n_files_discarded += 1
                continue
            segs = split_into_segments(audio)
            if not segs:                         # shorter than 1 s -> removed
                n_files_discarded += 1
                continue
            for i, seg in enumerate(segs):
                for f in features:
                    t0 = time.perf_counter()
                    feat = EXTRACTORS[f](seg)
                    seconds[f] += time.perf_counter() - t0
                    store[f].append(feat.astype(np.float32))
                y.append(label)
                groups.append(gid)
                seg_idx.append(i)
            file_names.append(f"{cls}/{fname}")
            gid += 1

    if not y:
        raise RuntimeError("No audio could be read. Check --data_dir and the "
                           "error messages above (soxr / ffmpeg / file format).")
    y = np.array(y, dtype=np.int64)
    groups = np.array(groups, dtype=np.int64)
    seg_idx = np.array(seg_idx, dtype=np.int64)
    n_seg = len(y)

    stats = {
        "n_classes": len(class_names),
        "files_found": n_files_total,
        "files_discarded_or_unreadable": n_files_discarded,
        "files_retained": int(gid),
        "segments_total": int(n_seg),
        "per_class": {c: {"files": int(len(np.unique(groups[y == i]))),
                          "segments": int((y == i).sum())}
                      for i, c in enumerate(class_names)},
        "extraction_ms_per_segment": {f: 1000.0 * seconds[f] / n_seg for f in features},
        "params": dict(sr=SR, segment_sec=SEGMENT_SEC, hop_length=HOP_LENGTH,
                       n_fft=N_FFT, n_mels=N_MELS, n_mfcc=N_MFCC,
                       cqt_n_bins=CQT_N_BINS, cqt_bins_per_octave=CQT_BINS_PER_OCTAVE,
                       cqt_fmin=CQT_FMIN, mel_htk=MEL_HTK),
    }

    out = {}
    for f in features:
        X = np.stack(store[f])
        stats.setdefault("native_shape", {})[f] = list(X.shape[1:])
        out[f] = X
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            np.savez_compressed(
                os.path.join(out_dir, f"{f}.npz"), X=X, y=y, groups=groups,
                seg_idx=seg_idx, class_names=np.array(class_names),
                file_names=np.array(file_names))
            print(f"saved {f}: X={X.shape}")
    if out_dir:
        with open(os.path.join(out_dir, "dataset_stats.json"), "w") as fh:
            json.dump(stats, fh, indent=2)
        print(f"files retained: {gid}/{n_files_total}, segments: {n_seg}")
    return out, y, groups, class_names, stats


def load_cached(path):
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def to_rgb_normalized(X, mean):
    """Repeat the 2-D feature 3x (RGB) and subtract a channel mean that was
    computed on the TRAINING partition only (no test-set statistics)."""
    X = np.repeat(X[..., np.newaxis], 3, axis=-1)
    return (X - mean).astype(np.float32)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", default="features")
    ap.add_argument("--features", nargs="+", default=list(FEATURES), choices=FEATURES)
    a = ap.parse_args()
    build_datasets(a.data_dir, a.features, a.out_dir)
