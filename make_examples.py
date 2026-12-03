"""Listening examples, spectrogram panels and a per-noise failure analysis for the report.

Picks dev utterances WITHOUT looking at results (random, one per noise type, fixed seed: the
handout asks for representative unselected examples), plus failure cases chosen from the
metrics. For each one it copies noisy / clean / each run's output into examples/<id>/ and
draws one spectrogram panel. Run from the project root on the SCC:

    python make_examples.py --runs conf_full fx_pesq20 fx_pesq80 --compare fx_pesq80 fx_pesq00

Failure analysis for chosen noise types (e.g. car and kitchen), with one run on its own:

    python make_examples.py --runs dccrn_e --noise car,kitchen --worst dccrn_e --out examples/car_kitchen

  --noise   restrict every pick to these noise types (labels from meta/dev.csv; the
            script lists the valid ones if a label is wrong)
  --worst   per selected noise type, the --n-failures files where that run's composite
            score is lowest
  --compare per selected noise type, the files where run A loses most SI-SDR vs run B

Besides the examples it writes, in --out:
  index.csv   every example with its metrics and band residuals
  summary.md  per noise type (all of them, the --noise ones marked): metrics of each run,
              the improvement over the noisy input, and where in frequency the error is left
              (residual = output - clean, in dB relative to the clean speech in that band;
              lower is better). For confidence intervals use scripts/analyze.py --group-col noise.

Each spectrogram panel also shows the residual of the first run: what is left (noise) or
lost (speech) after enhancement.

Needs preds/<run>/ and reports/<run>.json (written by scc/score_run.sh) and meta/dev.csv;
reports/noisy.json is used if present (python cli/evaluate.py --clean dev/clean
--enhanced dev/noisy --report reports/noisy.json). Analysis-only packages, not used by the
submission: pip install pandas soundfile matplotlib.
Audio stays on the SCC: download the examples folder with MobaXterm to listen.
"""
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import stft

BANDS = [(0, 500), (500, 2000), (2000, 8000)]          # Hz: low (car rumble), mid, high
BAND_NAMES = ["<0.5k", "0.5-2k", "2-8k"]


def metrics(run):
    rep = json.load(open(f"reports/{run}.json"))
    df = pd.DataFrame(rep["files"]).set_index("id")
    # per-file version of the course composite A = 0.4 P + 0.3 S + 0.3 R (same as scripts/analyze.py)
    df["composite"] = (0.40 * ((df.pesq - 1) / 3.5).clip(0, 1) + 0.30 * df.stoi.clip(0, 1)
                       + 0.30 * (df.si_sdr.clip(-10, 30) + 10) / 40)
    return df


def spec_db(x, sr=16000):
    _, _, z = stft(x, sr, nperseg=512, noverlap=384)
    return 20 * np.log10(np.abs(z) + 1e-8)


def band_residual_db(out, clean, sr=16000):
    """Residual (out - clean) energy relative to clean-speech energy, per band, in dB."""
    f, _, r = stft(out - clean, sr, nperseg=512, noverlap=384)
    _, _, c = stft(clean, sr, nperseg=512, noverlap=384)
    res = []
    for lo, hi in BANDS:
        sel = (f >= lo) & (f < hi)
        res.append(10 * np.log10((np.abs(r[sel]) ** 2).sum() / ((np.abs(c[sel]) ** 2).sum() + 1e-12) + 1e-12))
    return res


def pick_files(a, random_pool, failure_pool):
    """Ordered {id: [reasons]}; an id picked twice keeps both reasons."""
    picks = {}
    add = lambda uid, why: picks.setdefault(uid, []).append(why)
    rng = np.random.default_rng(a.seed)
    for noise, g in random_pool.groupby("noise"):
        ids = sorted(g.index)
        if a.n_random == 1:                  # same draws as the original one-per-noise version
            add(rng.choice(ids), "random")
        else:
            for uid in rng.choice(ids, size=min(a.n_random, len(ids)), replace=False):
                add(uid, "random")
    # failures: within each noise type when --noise is given, else over all files (as before)
    groups = list(failure_pool.groupby("noise")) if a.selected else [("all", failure_pool)]
    for noise, g in groups:
        if a.worst:
            scores = metrics(a.worst).composite.reindex(g.index).sort_values()
            for uid, v in scores.head(a.n_failures).items():
                add(uid, f"failure: lowest {a.worst} composite in {noise} ({v:.3f})")
        if a.compare:
            A, B = (metrics(r) for r in a.compare)
            drop = (A.si_sdr - B.si_sdr).reindex(g.index).sort_values()
            drop = drop[drop < 0]            # only files where A is actually worse than B
            for uid, d in drop.head(a.n_failures).items():
                add(uid, f"failure: SI-SDR {d:+.2f} dB ({a.compare[0]} vs {a.compare[1]})")
    return picks


def write_summary(a, meta, runs, M, out):
    """Per-noise metrics and band residuals over every dev file, selected noise types marked."""
    noisy = metrics("noisy") if Path("reports/noisy.json").exists() else None
    selected = set(a.selected)
    systems = ([("noisy input", noisy)] if noisy is not None else []) + [(r, M[r]) for r in runs]
    lines = ["# Failure analysis by noise type\n",
             f"Selected noise types: {', '.join(a.selected) or 'all'} (marked **bold**). "
             "Means over all dev files of each type; for 95% intervals run "
             "`python scripts/analyze.py ... --meta meta/dev.csv --group-col noise --interaction`.\n",
             "## Composite A (and SI-SDR dB) by noise type\n",
             "| noise | n | " + " | ".join(n for n, _ in systems) + " |", "|---|---|" + "---|" * len(systems)]
    for noise, g in meta.groupby("noise"):
        name = f"**{noise}**" if noise in selected else noise
        cells = [f"{df.composite.reindex(g.index).mean():.4f} ({df.si_sdr.reindex(g.index).mean():.1f})"
                 for _, df in systems]
        lines.append(f"| {name} | {len(g)} | " + " | ".join(cells) + " |")
    if noisy is not None:
        lines += ["", "## Improvement over the noisy input (composite A)\n",
                  "| noise | " + " | ".join(runs) + " |", "|---|" + "---|" * len(runs)]
        for noise, g in meta.groupby("noise"):
            name = f"**{noise}**" if noise in selected else noise
            cells = [f"{(M[r].composite - noisy.composite).reindex(g.index).mean():+.4f}" for r in runs]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")

    # band residuals over all files: where is the error left (low rumble? high-frequency clatter?)
    lines += ["", "## Residual (output - clean) relative to clean speech, per band, dB (lower is better)\n",
              "| noise | run | " + " | ".join(BAND_NAMES) + " |", "|---|---|" + "---|" * len(BANDS)]
    clean_cache = {}
    for noise, g in meta.groupby("noise"):
        name = f"**{noise}**" if noise in selected else noise
        for r in runs:
            vals = []
            for uid in g.index:
                if uid not in clean_cache:
                    clean_cache[uid] = sf.read(meta.loc[uid, "clean"])[0]
                y, _ = sf.read(f"preds/{r}/{uid}")
                vals.append(band_residual_db(y, clean_cache[uid]))
            lines.append(f"| {name} | {r} | " + " | ".join(f"{v:+.1f}" for v in np.mean(vals, axis=0)) + " |")

    if selected:
        sub = meta[meta.noise.isin(selected)]
        lines += ["", "## Selected noise types by input SNR (composite A)\n",
                  "| noise | SNR dB | n | " + " | ".join(n for n, _ in systems) + " |",
                  "|---|---|---|" + "---|" * len(systems)]
        for (noise, snr), g in sub.groupby(["noise", "snr_db"]):
            cells = [f"{df.composite.reindex(g.index).mean():.4f}" for _, df in systems]
            lines.append(f"| {noise} | {snr:g} | {len(g)} | " + " | ".join(cells) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="runs to show, e.g. conf_full fx_pesq20 fx_pesq80")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="pick failures where A loses most SI-SDR vs B")
    ap.add_argument("--worst", metavar="RUN", help="pick failures where RUN's composite score is lowest")
    ap.add_argument("--noise", help="comma-separated noise types to restrict to, e.g. car,kitchen")
    ap.add_argument("--n-failures", type=int, default=4, help="failures per noise type (--noise) or in total")
    ap.add_argument("--n-random", type=int, default=1, help="random (unselected) examples per noise type")
    ap.add_argument("--snr", type=int, default=None, help="restrict the random picks to one SNR label (e.g. 0)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="examples")
    a = ap.parse_args()

    meta = pd.read_csv("meta/dev.csv").set_index("id")
    labels = sorted(meta.noise.astype(str).unique())
    a.selected = []
    if a.noise:
        lower = {l.lower(): l for l in labels}
        wanted = [n.strip().lower() for n in a.noise.split(",") if n.strip()]
        bad = [n for n in wanted if n not in lower]
        if bad:
            sys.exit(f"unknown noise type(s) {bad}; meta/dev.csv has: {', '.join(labels)}")
        a.selected = [lower[n] for n in wanted]
    runs = list(dict.fromkeys(a.runs + ([a.worst] if a.worst else [])))   # --worst run is always shown

    failure_pool = meta if not a.selected else meta[meta.noise.isin(a.selected)]
    random_pool = failure_pool if a.snr is None else failure_pool[failure_pool.snr_db == a.snr]
    if random_pool.empty:
        sys.exit("no dev files match --noise / --snr")
    picks = pick_files(a, random_pool, failure_pool)

    M = {r: metrics(r) for r in runs}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for uid, reasons in picks.items():
        why = "; ".join(reasons)
        d = out / uid.replace(".wav", ""); d.mkdir(exist_ok=True)
        tracks = [("noisy", meta.loc[uid, "noisy"]), ("clean", meta.loc[uid, "clean"])] + [(r, f"preds/{r}/{uid}") for r in runs]
        audio = []
        for name, src in tracks:
            shutil.copy(src, d / f"{name}.wav")
            x, sr = sf.read(src); audio.append((name, x, sr))
        clean = audio[1][1]
        residual = (f"residual: {runs[0]} - clean", audio[2][1] - clean, audio[2][2])
        panels = audio + [residual]
        top = spec_db(clean, audio[1][2]).max()          # same colour scale for every panel, set by the clean signal
        fig, axes = plt.subplots(len(panels), 1, figsize=(7, 1.5 * len(panels)), sharex=True)
        for ax, (name, x, sr) in zip(axes, panels):
            ax.imshow(spec_db(x, sr), origin="lower", aspect="auto", vmin=top - 80, vmax=top, cmap="magma",
                      extent=[0, len(x) / sr, 0, sr / 2000])
            label = (f"{name}  PESQ {M[name].loc[uid,'pesq']:.2f}  SI-SDR {M[name].loc[uid,'si_sdr']:.1f} dB"
                     if name in M else name)
            ax.set_ylabel("kHz", fontsize=7); ax.set_title(label, fontsize=8, loc="left"); ax.tick_params(labelsize=7)
        axes[-1].set_xlabel("time (s)", fontsize=8)
        fig.suptitle(f"{uid}  {meta.loc[uid,'noise']}, {meta.loc[uid,'snr_db']} dB  ({why})", fontsize=8)
        fig.tight_layout(); fig.savefig(d / "spectrogram.png", dpi=150); plt.close(fig)
        row = {"id": uid, "noise": meta.loc[uid, "noise"], "snr_db": meta.loc[uid, "snr_db"], "why": why}
        for name, x, _ in audio[2:]:
            row.update({f"{name} PESQ": round(M[name].loc[uid, "pesq"], 2),
                        f"{name} SI-SDR": round(M[name].loc[uid, "si_sdr"], 1),
                        f"{name} composite": round(M[name].loc[uid, "composite"], 4)})
            row.update({f"{name} resid {b} dB": round(v, 1)
                        for b, v in zip(BAND_NAMES, band_residual_db(x, clean))})
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "index.csv", index=False)
    write_summary(a, meta, runs, M, out)
    print(f"wrote {len(rows)} examples to {out}/ (index.csv lists them; summary.md has the per-noise analysis)")


if __name__ == "__main__":
    main()
