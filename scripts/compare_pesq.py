"""torch-pesq (the training loss) vs. official PESQ (the evaluator) on our dev outputs.

For each run it scores every enhanced dev file with torch-pesq's MOS and compares it with the
official wideband PESQ already stored in reports/<run>.json. If the PESQ-loss models were
exploiting torch-pesq's approximations, torch-pesq would rise faster than official PESQ as the
weight w grows (points drifting above the diagonal) and the two would agree less.

Run from the project root on the SCC, env active (GPU optional, a few minutes on CPU):
    python compare_pesq.py --runs conf_full fx_pesq00 fx_pesq20 fx_pesq80
Writes reports/pesq_compare.csv (per utterance), reports/pesq_compare.md (summary) and
reports/pesq_compare.png (scatter plots).
"""
import argparse, csv, json
import numpy as np
import torch
from scipy.io import wavfile
from scipy.stats import pearsonr, spearmanr
from torch_pesq import PesqLoss
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    sr, x = wavfile.read(path)
    if x.dtype.kind == "i":
        x = x / float(np.iinfo(x.dtype).max)
    return torch.as_tensor(x, dtype=torch.float32), sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N files (quick test)")
    a = ap.parse_args()

    meta = {r["id"]: r for r in csv.DictReader(open("meta/dev.csv"))}
    pesq = PesqLoss(1.0, sample_rate=16000).to(a.device)
    rows, summary = [], []
    for run in a.runs:
        official = {f["id"]: f["pesq"] for f in json.load(open(f"reports/{run}.json"))["files"]}
        ids = sorted(official)[: a.limit]
        tp = []
        for i, uid in enumerate(ids):
            ref, sr = read(meta[uid]["clean"]); deg, sr2 = read(f"preds/{run}/{uid}")
            assert sr == sr2 == 16000 and len(ref) == len(deg), uid
            with torch.no_grad():
                m = pesq.mos(ref[None].to(a.device), deg[None].to(a.device))
            tp.append(float(m.reshape(-1)[0]))
            rows.append({"run": run, "id": uid, "noise": meta[uid]["noise"], "snr_db": meta[uid]["snr_db"],
                         "official_pesq": round(official[uid], 4), "torch_pesq": round(tp[-1], 4)})
            if (i + 1) % 200 == 0:
                print(f"{run}: {i + 1}/{len(ids)}")
        o, t = np.array([official[u] for u in ids]), np.array(tp)
        d = t - o
        summary.append(dict(run=run, n=len(ids), official=o.mean(), torch=t.mean(), bias=d.mean(),
                            rmse=np.sqrt(np.mean(d ** 2)), max_abs=np.abs(d).max(),
                            pearson=pearsonr(o, t)[0], spearman=spearmanr(o, t)[0]))
        print(f"{run}: official {o.mean():.3f}  torch-pesq {t.mean():.3f}  bias {d.mean():+.3f}  "
              f"RMSE {summary[-1]['rmse']:.3f}  Spearman {summary[-1]['spearman']:.4f}")

    with open("reports/pesq_compare.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # change from the first run (baseline) to each other run, per utterance: does torch-pesq gain more?
    base = {r["id"]: r for r in rows if r["run"] == a.runs[0]}
    lines = ["# torch-pesq vs. official PESQ on dev outputs", "",
             "| Run | n | official PESQ | torch-pesq | bias (torch − official) | RMSE | max abs diff | Pearson | Spearman |",
             "|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {s['run']} | {s['n']} | {s['official']:.3f} | {s['torch']:.3f} | {s['bias']:+.3f} | {s['rmse']:.3f} | "
              f"{s['max_abs']:.3f} | {s['pearson']:.4f} | {s['spearman']:.4f} |" for s in summary]
    lines += ["", f"Gain over {a.runs[0]} (per utterance, mean): if torch-pesq gains much more than official PESQ, the model exploits the approximation.",
              "", "| Run | official gain | torch-pesq gain | difference |", "|---|---|---|---|"]
    for run in a.runs[1:]:
        r = [x for x in rows if x["run"] == run]
        go = np.mean([x["official_pesq"] - base[x["id"]]["official_pesq"] for x in r])
        gt = np.mean([x["torch_pesq"] - base[x["id"]]["torch_pesq"] for x in r])
        lines.append(f"| {run} | {go:+.3f} | {gt:+.3f} | {gt - go:+.3f} |")
    worst = sorted(rows, key=lambda x: -abs(x["torch_pesq"] - x["official_pesq"]))[:10]
    lines += ["", "Largest disagreements:", "", "| run | id | noise | SNR | official | torch-pesq |", "|---|---|---|---|---|---|"]
    lines += [f"| {x['run']} | {x['id']} | {x['noise']} | {x['snr_db']} | {x['official_pesq']:.2f} | {x['torch_pesq']:.2f} |" for x in worst]
    open("reports/pesq_compare.md", "w").write("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, len(a.runs), figsize=(3.0 * len(a.runs), 3.1), dpi=200, sharex=True, sharey=True)
    for ax, s in zip(np.atleast_1d(axes), summary):
        r = [x for x in rows if x["run"] == s["run"]]
        ax.scatter([x["official_pesq"] for x in r], [x["torch_pesq"] for x in r], s=4, alpha=.5, color="#0B4F8A", lw=0)
        ax.plot([1, 4.6], [1, 4.6], color="#C1121F", lw=.8)
        ax.set_title(f"{s['run']}\nSpearman {s['spearman']:.3f}, bias {s['bias']:+.2f}", fontsize=7)
        ax.set_xlabel("official PESQ", fontsize=7); ax.tick_params(labelsize=6); ax.grid(alpha=.3)
    np.atleast_1d(axes)[0].set_ylabel("torch-pesq MOS", fontsize=7)
    fig.tight_layout(); fig.savefig("reports/pesq_compare.png")
    print("wrote reports/pesq_compare.csv, .md and .png")


if __name__ == "__main__":
    main()