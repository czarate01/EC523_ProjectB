#!/usr/bin/env python3
"""Resource numbers for the report: parameters, time per epoch, GPU-hours, and
peak allocated memory (training and inference), as the handout asks.

1) Training summary, from runs/NAME/{config.json, log.csv, resources.csv}:

    python scripts/resources.py summary runs/dccrn_e runs/clstm_run --out reports/resources.md

   Time per epoch depends on the GPU, so it is broken down by GPU type
   (resources.csv records the GPU of every epoch; runs trained before it
   existed show "unknown"). GPU-hours = sum of epoch times in log.csv.

2) Inference memory / latency / RTF of one trained run, on the current GPU.
   For the report, run it on an L40S:

    qrsh -P ec523kb -l gpus=1 -l gpu_type=L40S -pe omp 4 -l h_rt=01:00:00
    python scripts/resources.py inference dccrn_e

   It loads runs/NAME/model.py (written by scc/score_run.sh, so score the run
   first) and runs/NAME/best.safetensors, and writes inference_resources.json
   next to the checkpoint.

To measure *training* memory and epoch time on an L40S, train one epoch there:

    qrsh -P ec523kb -l gpus=1 -l gpu_type=L40S -pe omp 8 -l h_rt=01:00:00
    python train.py --train-manifest meta/train.csv --dev-manifest meta/dev.csv \
        --epochs 1 --workers 6 --out runs/dccrn_e_l40s      # plus the run's model flags
    python scripts/resources.py summary runs/dccrn_e_l40s
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAIN_MEMORY_LIMIT_GIB = 32.0      # handout: peak allocated training memory on one L40S
PARAM_LIMIT = 15_000_000           # handout: trainable parameters


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def summarize_run(run: Path) -> dict:
    log = read_csv(run / "log.csv")
    if not log:
        raise SystemExit(f"{run}: no log.csv (has it finished an epoch?)")
    res = {int(r["epoch"]): r for r in read_csv(run / "resources.csv")}
    config = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}

    by_gpu = defaultdict(list)          # GPU name -> epoch times (s)
    train_by_gpu = defaultdict(list)    # GPU name -> training-only times (s)
    for row in log:
        r = res.get(int(row["epoch"]))
        gpu = r["gpu"] if r else "unknown"
        by_gpu[gpu].append(float(row["epoch_seconds"]))
        if r:
            train_by_gpu[gpu].append(float(r["train_seconds"]))
    peak_all = max(float(r["peak_mem_gib"]) for r in log)
    peak_train = max((float(r["peak_train_gib"]) for r in res.values()), default=None)
    peak_dev = max((float(r["peak_dev_gib"]) for r in res.values()), default=None)

    rtf = None
    run_json = ROOT / "preds" / run.name / "run.json"   # written by enhance.py via score_run.sh
    if run_json.exists():
        rtf = json.loads(run_json.read_text()).get("rtf")
    return {
        "run": run.name,
        "parameters": config.get("parameters"),
        "epochs": len(log),
        "gpu_hours": sum(float(r["epoch_seconds"]) for r in log) / 3600,
        "epoch_seconds_by_gpu": {g: {"epochs": len(v), "median": float(np.median(v)),
                                     "mean": float(np.mean(v))} for g, v in by_gpu.items()},
        "train_seconds_by_gpu": {g: float(np.median(v)) for g, v in train_by_gpu.items()},
        "peak_gib": peak_all,
        "peak_train_gib": peak_train,
        "peak_dev_gib": peak_dev,
        "dev_rtf_score_run": rtf,
    }


def fmt(x, spec):
    return "-" if x is None else format(x, spec)


def cmd_summary(args) -> None:
    rows = [summarize_run(Path(r)) for r in args.runs]
    lines = ["| run | params | epochs | median s/epoch (train only) by GPU | GPU-hours | "
             "peak train GiB | peak dev-eval GiB | dev RTF | within limits |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in rows:
        times = "; ".join(
            f"{g}: {v['median']:.0f} s ({fmt(s['train_seconds_by_gpu'].get(g), '.0f')}) x{v['epochs']}"
            for g, v in s["epoch_seconds_by_gpu"].items())
        peak_train = s["peak_train_gib"] if s["peak_train_gib"] is not None else s["peak_gib"]
        ok = (peak_train <= TRAIN_MEMORY_LIMIT_GIB and
              (s["parameters"] is None or s["parameters"] <= PARAM_LIMIT))
        lines.append(f"| {s['run']} | {fmt(s['parameters'], ',')} | {s['epochs']} | {times} | "
                     f"{s['gpu_hours']:.2f} | {fmt(s['peak_train_gib'], '.2f')} | "
                     f"{fmt(s['peak_dev_gib'], '.2f')} | {fmt(s['dev_rtf_score_run'], '.4f')} | "
                     f"{'yes' if ok else 'NO'} |")
    notes = [
        "",
        "- s/epoch includes the dev evaluation; the value in brackets is training only.",
        "- Peak memory is torch.cuda.max_memory_allocated (allocated, not reserved), the "
        "quantity the 32 GiB limit refers to. Runs from before resources.csv only have "
        "the combined peak, shown in the limits check.",
        "- GPU-hours sum finished epochs only (no start-up time or epochs cut off by a time limit).",
        "- dev RTF comes from score_run.sh (enhance.py wall time / audio time, first file not "
        "warmed up, GPU type not recorded). Use `resources.py inference` on an L40S for the report.",
    ]
    text = "\n".join(lines + notes) + "\n"
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print(f"wrote {args.out}")


def cmd_inference(args) -> None:
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str(ROOT / "cli"))
    from common import SAMPLE_RATE, read_wav, wav_paths  # noqa: E402
    from enhance import load_submission  # noqa: E402

    run = ROOT / "runs" / args.run
    source = args.source or run / "model.py"
    checkpoint = args.checkpoint or run / "best.safetensors"
    if not source.exists():
        raise SystemExit(f"{source} not found: run `bash scc/score_run.sh {args.run} ...` first, "
                         "or pass --source")
    files = sorted(wav_paths(args.input))
    if args.limit:
        files = files[: args.limit]
    if len(files) <= args.warmup:
        raise SystemExit(f"need more than --warmup {args.warmup} files in {args.input}")

    device = torch.device(args.device)
    cuda = device.type == "cuda"
    gpu = torch.cuda.get_device_name(device) if cuda else "cpu"
    if cuda and "L40S" not in gpu:
        print(f"WARNING: running on {gpu}, not an L40S; the handout asks for L40S numbers.")

    model = load_submission(source).build_enhancer(SAMPLE_RATE)
    model.load_state_dict(load_file(str(checkpoint), device="cpu"), strict=True)
    model.to(device).eval()
    params = sum(p.numel() for p in model.parameters())

    def run_one(path):
        rate, x = read_wav(path)
        if rate != SAMPLE_RATE:
            raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz, got {rate}")
        tensor = torch.from_numpy(x).view(1, -1).to(device)   # copy to GPU is not timed
        if cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            model.enhance(tensor, SAMPLE_RATE)
        if cuda:
            torch.cuda.synchronize(device)
        return time.perf_counter() - t0, len(x) / SAMPLE_RATE

    for path in files[: args.warmup]:          # warm-up: CUDA context, cuDNN, allocator
        run_one(path)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)   # peak still counts the resident weights
    times, durations = [], []
    for path in files[args.warmup:]:
        t, d = run_one(path)
        times.append(t)
        durations.append(d)
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if cuda else None

    times, durations = np.array(times), np.array(durations)
    result = {
        "run": args.run, "gpu": gpu, "torch": torch.__version__, "parameters": params,
        "checkpoint": str(checkpoint), "input": str(args.input),
        "timed_files": int(len(times)), "warmup_files": args.warmup,
        "audio_seconds": float(durations.sum()), "compute_seconds": float(times.sum()),
        "rtf": float(times.sum() / durations.sum()),
        "latency_ms_median": float(np.median(times) * 1000),
        "latency_ms_p95": float(np.percentile(times, 95) * 1000),
        "latency_ms_max": float(times.max() * 1000),
        "longest_file_seconds": float(durations.max()),
        "peak_allocated_gib": peak,
        "protocol": (f"batch 1, one whole utterance per call through model.enhance(), float32, "
                     f"torch.inference_mode(); {args.warmup} untimed warm-up files first; each "
                     f"call timed with time.perf_counter() between torch.cuda.synchronize() calls; "
                     f"file reading and the copy to the GPU are not timed; RTF = total compute "
                     f"seconds / total audio seconds; peak = torch.cuda.max_memory_allocated() "
                     f"over the timed files, including the model weights."),
    }
    out = checkpoint.parent / "inference_resources.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    for k in ("gpu", "parameters", "timed_files", "rtf", "latency_ms_median", "latency_ms_p95",
              "longest_file_seconds", "peak_allocated_gib"):
        print(f"{k:>22}: {result[k]}")
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary", help="training time/memory table for one or more runs")
    s.add_argument("runs", nargs="+", help="run folders, e.g. runs/dccrn_e")
    s.add_argument("--out", type=Path, help="also write the table to this .md file")
    s.set_defaults(func=cmd_summary)
    i = sub.add_parser("inference", help="measure inference memory/latency/RTF on this GPU")
    i.add_argument("run", help="run name under runs/, e.g. dccrn_e")
    i.add_argument("--input", type=Path, default=ROOT / "dev" / "noisy")
    i.add_argument("--source", type=Path, help="model.py (default: runs/RUN/model.py)")
    i.add_argument("--checkpoint", type=Path, help="default: runs/RUN/best.safetensors")
    i.add_argument("--warmup", type=int, default=5)
    i.add_argument("--limit", type=int, default=0, help="time only the first N files (0 = all)")
    i.add_argument("--device", default="cuda")
    i.set_defaults(func=cmd_inference)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
