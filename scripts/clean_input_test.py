#!/usr/bin/env python3
"""Clean-input test for one scored run (handout: "clean-input test"; Sections on
clean-input preservation, output statistics, and what the evaluator checks).

    python scripts/clean_input_test.py RUN            # run from the project root

Needs what scc/score_run.sh RUN produced: runs/RUN/model.py, runs/RUN/best.safetensors,
preds/RUN, preds/RUN_clean and reports/RUN_clean.json. score_run.sh calls this
script at the end. Three parts:

  A. Clean-input preservation: metrics of the model run on clean speech
     (an identity mapping scores A = 1.0), level change, and the worst
     utterances to listen to.
  B. Output statistics for the noisy-input and clean-input runs: peak,
     clipped-sample count, DC offset, length and finiteness.
  C. Edge inputs through model.enhance(): quiet, full-scale, very short,
     silent, and long inputs, each run twice to check for identical output.

Writes reports/RUN_clean_test.md. Exits with status 1 if any check FAILs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cli"))
from common import SAMPLE_RATE, read_wav, wav_paths  # noqa: E402
from metrics import normalize_pesq, normalize_si_sdr, normalize_stoi  # noqa: E402

CLIP_LEVEL = 0.9999   # |y| at or above this counts as a clipped (saturated) sample


def rms_db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(x.astype(np.float64) ** 2) + 1e-12))


def composite(f: dict) -> float:
    return (0.40 * normalize_pesq(f["pesq"]) + 0.30 * normalize_stoi(f["stoi"])
            + 0.30 * normalize_si_sdr(f["si_sdr"]))


def output_stats(inputs: Path, outputs: Path) -> dict:
    """Peak / clipping / DC / length checks of every output WAV against its input."""
    peaks, dcs, gains, clipped, clipped_files, problems = [], [], [], 0, 0, []
    out_ids = {p.relative_to(outputs).as_posix() for p in wav_paths(outputs)}
    in_paths = wav_paths(inputs)
    missing = {p.relative_to(inputs).as_posix() for p in in_paths} - out_ids
    if missing:
        problems.append(f"{len(missing)} outputs missing, e.g. {sorted(missing)[:3]}")
    for src in in_paths:
        rel = src.relative_to(inputs).as_posix()
        if rel not in out_ids:
            continue
        _, x = read_wav(src)
        _, y = read_wav(outputs / rel)          # also rejects non-finite audio
        if len(y) != len(x):
            problems.append(f"{rel}: length {len(y)} vs input {len(x)}")
            continue
        n_clip = int(np.sum(np.abs(y) >= CLIP_LEVEL))
        clipped += n_clip
        clipped_files += n_clip > 0
        peaks.append(float(np.max(np.abs(y))))
        dcs.append(float(np.mean(y)))
        gains.append(rms_db(y) - rms_db(x))
    peaks, dcs, gains = np.array(peaks), np.array(dcs), np.array(gains)
    if peaks.size and peaks.max() > 1.0:
        problems.append(f"peak {peaks.max():.4f} > 1.0 (the runner rejects this)")
    return {"files": int(peaks.size), "max_peak": float(peaks.max()) if peaks.size else None,
            "clipped_samples": clipped, "files_with_clipping": int(clipped_files),
            "max_abs_dc": float(np.abs(dcs).max()) if dcs.size else None,
            "mean_dc": float(dcs.mean()) if dcs.size else None,
            "gain_db_median": float(np.median(gains)) if gains.size else None,
            "gain_db_p5": float(np.percentile(gains, 5)) if gains.size else None,
            "problems": problems}


def edge_inputs(clean_files: list[Path]) -> list[tuple[str, np.ndarray]]:
    _, x = read_wav(clean_files[0])
    peak = float(np.max(np.abs(x)))
    long = []
    for p in clean_files:                       # real speech, concatenated to ~60 s
        long.append(read_wav(p)[1])
        if sum(map(len, long)) >= 60 * SAMPLE_RATE:
            break
    t = np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE
    return [
        ("clean utterance as is", x),
        ("quiet: -40 dB", x * 0.01),
        ("full scale: peak 1.0", x / peak),
        ("full-scale square wave", np.sign(np.sin(2 * np.pi * 200 * t))),
        ("short: 1 sample", x[:1]),
        ("short: 50 samples", x[:50]),
        ("short: 399 samples (< 1 window)", x[:399]),
        ("short: 0.1 s", x[: SAMPLE_RATE // 10]),
        ("silence: 2 s of zeros", np.zeros(2 * SAMPLE_RATE)),
        ("long: ~60 s", np.concatenate(long)),
    ]


def run_edge_checks(source: Path, checkpoint: Path, clean_files, device_name: str) -> list[dict]:
    import torch
    from safetensors.torch import load_file
    from enhance import load_submission

    device = torch.device(device_name)
    model = load_submission(source).build_enhancer(SAMPLE_RATE)
    model.load_state_dict(load_file(str(checkpoint), device="cpu"), strict=True)
    model.to(device).eval()
    rows = []
    for name, x in edge_inputs(clean_files):
        tensor = torch.from_numpy(np.asarray(x, dtype=np.float32)).view(1, -1).to(device)
        row = {"input": name, "samples": int(tensor.shape[-1])}
        try:
            with torch.inference_mode():
                y1 = model.enhance(tensor, SAMPLE_RATE)
                y2 = model.enhance(tensor, SAMPLE_RATE)
        except Exception as exc:                 # report, don't stop the other checks
            row.update(ok=False, note=f"error: {type(exc).__name__}: {exc}"[:200])
            rows.append(row)
            continue
        y = y1.detach().float().cpu().numpy().reshape(-1)
        checks = {"same length": tuple(y1.shape) == tuple(tensor.shape),
                  "finite": bool(np.isfinite(y).all()),
                  "peak <= 1.0": bool(np.abs(y).max() <= 1.0) if y.size else False,
                  "identical when run twice": bool(torch.equal(y1, y2))}
        failed = [k for k, v in checks.items() if not v]
        row.update(ok=not failed, peak=float(np.abs(y).max()) if y.size else None,
                   clipped=int(np.sum(np.abs(y) >= CLIP_LEVEL)),
                   gain_db=rms_db(y) - rms_db(np.asarray(x)) if np.any(x) else None,
                   note="failed: " + ", ".join(failed) if failed else "")
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run name, e.g. dccrn_e")
    ap.add_argument("--dev", type=Path, default=ROOT / "dev", help="folder with clean/ and noisy/")
    ap.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    ap.add_argument("--worst", type=int, default=10, help="how many worst clean-input files to list")
    args = ap.parse_args()

    run = args.run
    source, checkpoint = ROOT / "runs" / run / "model.py", ROOT / "runs" / run / "best.safetensors"
    clean_report = ROOT / "reports" / f"{run}_clean.json"
    preds_noisy, preds_clean = ROOT / "preds" / run, ROOT / "preds" / f"{run}_clean"
    needed = [source, checkpoint, clean_report, preds_noisy, preds_clean]
    if any(not p.exists() for p in needed):
        raise SystemExit("missing " + ", ".join(str(p) for p in needed if not p.exists())
                         + f"\nrun `bash scc/score_run.sh {run} ...` first")
    if args.device is None:
        import torch
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    fails = []
    lines = [f"# Clean-input test: {run}\n"]

    # A. clean-input preservation
    rep = json.loads(clean_report.read_text())
    lines += ["## A. Clean-input preservation (model run on clean dev speech)\n",
              "| | PESQ | STOI | SI-SDR (dB) | A(D_clean) |", "|---|---|---|---|---|",
              f"| {run} | {rep['pesq']:.3f} | {rep['stoi']:.4f} | {rep['si_sdr']:.2f} | {rep['quality']:.4f} |",
              "| identity (output = input) | ~4.64 | 1.0000 | capped at 30 | 1.0000 |", "",
              f"Credit lost on clean inputs: {1 - rep['quality']:.4f} of A(D_clean), i.e. "
              f"{15 * (1 - rep['quality']):.2f} leaderboard points (clean inputs weigh 15%).", ""]
    files = sorted(rep["files"], key=composite)
    lines += [f"Worst {args.worst} clean-input files (listen: dev/clean/ID vs preds/{run}_clean/ID):\n",
              "| id | PESQ | STOI | SI-SDR (dB) | A |", "|---|---|---|---|---|"]
    lines += [f"| {f['id']} | {f['pesq']:.3f} | {f['stoi']:.4f} | {f['si_sdr']:.2f} | {composite(f):.4f} |"
              for f in files[: args.worst]]

    # B. output statistics
    lines += ["", "## B. Output statistics\n",
              f"Clipped = samples with |y| >= {CLIP_LEVEL}. Gain = output minus input RMS level per file.\n",
              "| input set | files | max peak | clipped samples (files) | max abs DC | mean DC | "
              "gain dB median (5th pct) | problems |", "|---|---|---|---|---|---|---|---|"]
    for label, inputs, outputs in (("noisy", args.dev / "noisy", preds_noisy),
                                   ("clean", args.dev / "clean", preds_clean)):
        s = output_stats(inputs, outputs)
        fails += [f"{label} outputs: {p}" for p in s["problems"]]
        lines.append(f"| {label} | {s['files']} | {s['max_peak']:.4f} | {s['clipped_samples']} "
                     f"({s['files_with_clipping']}) | {s['max_abs_dc']:.2e} | {s['mean_dc']:+.2e} | "
                     f"{s['gain_db_median']:+.2f} ({s['gain_db_p5']:+.2f}) | "
                     f"{'; '.join(s['problems']) or 'none'} |")
    lines += ["", "Clipped samples mean the output clamp in DCCRN.forward was active. The handout "
              "says not to clip outputs, so explain any non-zero count in the report."]

    # C. edge inputs
    rows = run_edge_checks(source, checkpoint, wav_paths(args.dev / "clean"), args.device)
    lines += ["", f"## C. Edge inputs through model.enhance() on {args.device}\n",
              "| input | samples | result | peak | clipped | gain dB | note |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        if not r["ok"]:
            fails.append(f"edge input '{r['input']}': {r['note']}")
        peak = "-" if r.get("peak") is None else f"{r['peak']:.4f}"
        gain = "-" if r.get("gain_db") is None else f"{r['gain_db']:+.2f}"
        lines.append(f"| {r['input']} | {r['samples']} | {'ok' if r['ok'] else 'FAIL'} | {peak} | "
                     f"{r.get('clipped', '-')} | {gain} | {r['note']} |")

    lines += ["", "## Result\n", "FAIL:\n" + "\n".join(f"- {f}" for f in fails) if fails else "All checks passed."]
    text = "\n".join(lines) + "\n"
    print(text)
    out = ROOT / "reports" / f"{run}_clean_test.md"
    out.write_text(text)
    print(f"wrote {out}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
