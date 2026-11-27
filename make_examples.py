"""Listening examples and spectrogram panels for the report and presentation.

Picks dev utterances WITHOUT looking at results (random, one per noise type, fixed seed: the
handout asks for representative unselected examples), plus the failure cases with the largest
SI-SDR drop between two runs. For each one it copies noisy / clean / each run's output into
examples/<id>/ and draws one spectrogram panel. Run from the project root on the SCC:

    python make_examples.py --runs conf_full fx_pesq20 fx_pesq80 --compare fx_pesq80 fx_pesq00

Needs preds/<run>/ (written by scc/score_run.sh), reports/<run>.json and meta/dev.csv.
Audio stays on the SCC: download the examples folder with MobaXterm to listen.
"""
import argparse, json, shutil
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import stft


def metrics(run):
    rep = json.load(open(f"reports/{run}.json"))
    return pd.DataFrame(rep["files"]).set_index("id")


def spec_db(x, sr=16000):
    _, _, z = stft(x, sr, nperseg=512, noverlap=384)
    return 20 * np.log10(np.abs(z) + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="runs to show, e.g. conf_full fx_pesq20 fx_pesq80")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="pick failures where A loses most SI-SDR vs B")
    ap.add_argument("--n-failures", type=int, default=4)
    ap.add_argument("--snr", type=int, default=None, help="restrict the random picks to one SNR label (e.g. 0)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="examples")
    a = ap.parse_args()

    meta = pd.read_csv("meta/dev.csv").set_index("id")
    rng = np.random.default_rng(a.seed)
    pool = meta if a.snr is None else meta[meta.snr_db == a.snr]
    picks = [(rng.choice(sorted(g.index)), "random") for _, g in pool.groupby("noise")]
    if a.compare:
        A, B = (metrics(r) for r in a.compare)
        drop = (A.si_sdr - B.si_sdr).sort_values()
        picks += [(i, f"failure: SI-SDR {d:+.2f} dB ({a.compare[0]} vs {a.compare[1]})") for i, d in drop.head(a.n_failures).items()]

    M = {r: metrics(r) for r in a.runs}
    out = Path(a.out); out.mkdir(exist_ok=True)
    rows = []
    for uid, why in picks:
        d = out / uid.replace(".wav", ""); d.mkdir(exist_ok=True)
        tracks = [("noisy", meta.loc[uid, "noisy"]), ("clean", meta.loc[uid, "clean"])] + [(r, f"preds/{r}/{uid}") for r in a.runs]
        audio = []
        for name, src in tracks:
            shutil.copy(src, d / f"{name}.wav")
            x, sr = sf.read(src); audio.append((name, x, sr))
        top = spec_db(audio[1][1], audio[1][2]).max()          # same colour scale for every panel, set by the clean signal
        fig, axes = plt.subplots(len(audio), 1, figsize=(7, 1.5 * len(audio)), sharex=True)
        for ax, (name, x, sr) in zip(axes, audio):
            ax.imshow(spec_db(x, sr), origin="lower", aspect="auto", vmin=top - 80, vmax=top, cmap="magma",
                      extent=[0, len(x) / sr, 0, sr / 2000])
            label = name if name in ("noisy", "clean") else f"{name}  PESQ {M[name].loc[uid,'pesq']:.2f}  SI-SDR {M[name].loc[uid,'si_sdr']:.1f} dB"
            ax.set_ylabel("kHz", fontsize=7); ax.set_title(label, fontsize=8, loc="left"); ax.tick_params(labelsize=7)
        axes[-1].set_xlabel("time (s)", fontsize=8)
        fig.suptitle(f"{uid}  {meta.loc[uid,'noise']}, {meta.loc[uid,'snr_db']} dB  ({why})", fontsize=9)
        fig.tight_layout(); fig.savefig(d / "spectrogram.png", dpi=150); plt.close(fig)
        rows.append({"id": uid, "noise": meta.loc[uid, "noise"], "snr_db": meta.loc[uid, "snr_db"], "why": why,
                     **{f"{r} PESQ": round(M[r].loc[uid, "pesq"], 2) for r in a.runs},
                     **{f"{r} SI-SDR": round(M[r].loc[uid, "si_sdr"], 1) for r in a.runs}})
    pd.DataFrame(rows).to_csv(out / "index.csv", index=False)
    print(f"wrote {len(rows)} examples to {out}/ (index.csv lists them)")


if __name__ == "__main__":
    main()