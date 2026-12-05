"""
Clearer version of Fig. 2 plus the matching table (reviewer comment 5).

Writes mel_scale_table.csv, mel_scale_table.tex and mel_scale.png.
Both mel definitions are listed because Eq. (3) of the paper is the HTK
formula, whereas librosa's default (htk=False) is the Slaney formula:
  HTK    : Mel(f) = 2595 * log10(1 + f / 700)
  Slaney : linear below 1 kHz, logarithmic above.
"""
import csv
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FREQS = [0, 100, 200, 300, 500, 700, 1000, 1500, 2000, 3000, 4000,
         6000, 8000, 11025]          # 11025 Hz = Nyquist of sr = 22050


def htk(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, float) / 700.0)


rows = [[f, float(htk(f)), float(librosa.hz_to_mel(f, htk=False))] for f in FREQS]

with open("mel_scale_table.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["frequency_Hz", "mel_HTK_eq3", "mel_Slaney_librosa_default"])
    w.writerows([[r[0], f"{r[1]:.1f}", f"{r[2]:.1f}"] for r in rows])

with open("mel_scale_table.tex", "w") as fh:
    fh.write("\\begin{table}[h]\n\\centering\n"
             "\\caption{Frequency (Hz) and corresponding Mel values}\n"
             "\\begin{tabular}{rrr}\n\\hline\n"
             "$f$ (Hz) & Mel (HTK, Eq.~3) & Mel (Slaney) \\\\\n\\hline\n")
    for f, a, b in rows:
        fh.write(f"{f} & {a:.1f} & {b:.1f} \\\\\n")
    fh.write("\\hline\n\\end{tabular}\n\\end{table}\n")

f = np.linspace(0, 11025, 1000)
fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=300)
ax.plot(f, htk(f), color="tab:blue", lw=2, label="HTK: 2595·log10(1 + f/700)")
ax.plot(f, librosa.hz_to_mel(f, htk=False), color="tab:orange", lw=2, ls="--",
        label="Slaney (librosa default)")
ax.plot(f, htk(11025) * f / 11025, color="gray", lw=1, ls=":",
        label="linear reference")
ax.scatter([r[0] for r in rows], [r[1] for r in rows], color="tab:blue", s=22, zorder=3)
for x, yv in ((1000, htk(1000)), (4000, htk(4000))):
    ax.annotate(f"{x} Hz → {yv:.0f} mel", (x, yv), textcoords="offset points",
                xytext=(10, -16), fontsize=8, arrowprops=dict(arrowstyle="-", lw=0.6))
ax.set_xlabel("Frequency (Hz)", fontsize=11)
ax.set_ylabel("Mel frequency (mel)", fontsize=11)
ax.set_xlim(0, 11025)
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig("mel_scale.png")
print("wrote mel_scale_table.csv, mel_scale_table.tex, mel_scale.png")
