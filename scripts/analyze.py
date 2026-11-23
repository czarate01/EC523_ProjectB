#!/usr/bin/env python3
"""Compare systems from cli/evaluate.py reports: overall table, per-SNR
breakdown, and paired bootstrap 95% intervals against a baseline.

    python scripts/analyze.py \
        --report noisy=reports/noisy.json \
        --report dccrn_e=reports/dccrn_e.json \
        --report clean_prob=reports/clean_prob.json \
        --baseline dccrn_e --meta meta/dev.csv --group-col noise --interaction \
        --out results.md

--meta is a CSV with columns id and snr_db: meta/dev.csv from make_split.py
or the CSV from check_pairs.py. Any other column, e.g. the noise type, can be
used with --group-col. Each breakdown (SNR bin, --group-col, and with
--interaction every SNR bin x group-col cell) gets a table of means and a
table of paired bootstrap 95% intervals vs. the baseline, resampled over the
utterance IDs inside that group.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

METRICS = ["pesq", "stoi", "si_sdr", "composite"]


def composite(p, s, r):
    """Per-utterance version of the course's A = 0.4 P + 0.3 S + 0.3 R.
    Its mean over utterances equals the course's A(D)."""
    return (0.40 * np.clip((p - 1.0) / 3.5, 0, 1) + 0.30 * np.clip(s, 0, 1)
            + 0.30 * (np.clip(r, -10, 30) + 10) / 40)


def load_report(path: Path) -> dict[str, dict[str, float]]:
    files = json.loads(path.read_text())["files"]
    out = {}
    for f in files:
        m = {"pesq": f["pesq"], "stoi": f["stoi"], "si_sdr": f["si_sdr"]}
        m["composite"] = float(composite(np.float64(f["pesq"]), np.float64(f["stoi"]),
                                         np.float64(f["si_sdr"])))
        out[f["id"]] = m
    return out


def paired_bootstrap(diff: np.ndarray, n: int = 10_000, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return diff.mean(), lo, hi


def snr_labels(edges: list[float]) -> list[str]:
    return [f"< {edges[0]:g}"] + [f"{a:g} to {b:g}" for a, b in zip(edges, edges[1:])] + [f">= {edges[-1]:g}"]


def snr_group(snr: float, edges: list[float]) -> str:
    return snr_labels(edges)[int(np.searchsorted(edges, snr, side="right"))]


def group_order(groups, edges: list[float]) -> list[str]:
    """Groups sorted with SNR bins low to high (also as the first part of 'SNR / noise')."""
    rank = {label: i for i, label in enumerate(snr_labels(edges))}
    def key(g):
        head, _, tail = g.partition(" / ")
        return (rank.get(head, -1), g if head not in rank else tail)
    return sorted(set(groups), key=key)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="append", required=True, help="name=path/to/report.json")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--meta", type=Path)
    ap.add_argument("--snr-edges", default="2.5,7.5,12.5", help="SNR bin edges in dB")
    ap.add_argument("--group-col", help="extra --meta column to break down by, e.g. noise type")
    ap.add_argument("--interaction", action="store_true",
                    help="also break down by every (SNR bin, --group-col) cell")
    ap.add_argument("--group-metric", default="composite", choices=METRICS,
                    help="metric for the per-group tables (default: composite)")
    ap.add_argument("--min-group-n", type=int, default=5,
                    help="groups with fewer utterances get no interval")
    ap.add_argument("--n-boot", type=int, default=10_000, help="bootstrap resamples")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.interaction and not args.group_col:
        ap.error("--interaction needs --group-col")

    reports = {}
    for spec in args.report:
        name, path = spec.split("=", 1)
        reports[name] = load_report(Path(path))
    ids = sorted(set.intersection(*(set(r) for r in reports.values())))
    if any(len(r) != len(ids) for r in reports.values()):
        raise ValueError("reports cover different utterances; compare on the same set")
    vals = {n: {m: np.array([r[i][m] for i in ids]) for m in METRICS} for n, r in reports.items()}

    lines = [f"Utterances: {len(ids)}\n", "## Overall (means)\n",
             "| system | PESQ | STOI | SI-SDR (dB) | composite A |", "|---|---|---|---|---|"]
    for n, v in vals.items():
        lines.append(f"| {n} | {v['pesq'].mean():.3f} | {v['stoi'].mean():.4f} | "
                     f"{v['si_sdr'].mean():.2f} | {v['composite'].mean():.4f} |")

    lines += ["", f"## Difference vs. {args.baseline} (paired bootstrap 95% CI over utterances)\n",
              "| system | metric | mean diff | 95% CI |", "|---|---|---|---|"]
    base = vals[args.baseline]
    for n, v in vals.items():
        if n == args.baseline:
            continue
        for m in METRICS:
            d, lo, hi = paired_bootstrap(v[m] - base[m], args.n_boot)
            lines.append(f"| {n} | {m} | {d:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")

    if args.meta:
        with args.meta.open() as f:
            meta = {row["id"]: row for row in csv.DictReader(f)}
        missing = [i for i in ids if i not in meta]
        if missing:
            raise ValueError(f"{len(missing)} ids missing from --meta, e.g. {missing[:3]}")
        edges = [float(x) for x in args.snr_edges.split(",")]
        if args.group_col and args.group_col not in meta[ids[0]]:
            raise ValueError(f"--meta has no column '{args.group_col}'")
        snr_groups = [snr_group(float(meta[i]["snr_db"]), edges) for i in ids]
        groupings = [("input SNR (dB)", snr_groups)]
        if args.group_col:
            col_groups = [meta[i][args.group_col] for i in ids]
            groupings.append((args.group_col, col_groups))
            if args.interaction:
                groupings.append((f"input SNR (dB) x {args.group_col}",
                                  [f"{s} / {c}" for s, c in zip(snr_groups, col_groups)]))
        metric = args.group_metric
        others = [n for n in vals if n != args.baseline]
        for title, groups in groupings:
            groups = np.array(groups)
            lines += ["", f"## {metric} by {title}\n",
                      "| group | n | " + " | ".join(vals) + " |", "|---|---|" + "---|" * len(vals)]
            for g in group_order(groups, edges):
                sel = groups == g
                cells = " | ".join(f"{v[metric][sel].mean():.4f}" for v in vals.values())
                lines.append(f"| {g} | {sel.sum()} | {cells} |")
            if not others:
                continue
            # Paired bootstrap inside each group: resample that group's utterance IDs.
            lines += ["", f"## {metric} difference vs. {args.baseline} by {title} "
                          "(paired bootstrap 95% CI; * = interval excludes 0)\n",
                      "| group | n | " + " | ".join(others) + " |", "|---|---|" + "---|" * len(others)]
            for g in group_order(groups, edges):
                sel = groups == g
                cells = []
                for n in others:
                    diff = vals[n][metric][sel] - base[metric][sel]
                    if sel.sum() < args.min_group_n:
                        cells.append(f"{diff.mean():+.4f} (n too small)")
                        continue
                    d, lo, hi = paired_bootstrap(diff, args.n_boot)
                    star = "*" if lo > 0 or hi < 0 else ""
                    cells.append(f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]{star}")
                lines.append(f"| {g} | {sel.sum()} | " + " | ".join(cells) + " |")
            lines.append(f"\nIntervals are per group and not corrected for multiple comparisons: "
                         f"with {len(set(groups))} groups, a few may exclude 0 by chance.")

    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
