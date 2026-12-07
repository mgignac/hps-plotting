#!/usr/bin/env python
"""Compare two productions (e.g. pass5 vs pass6) observable by observable.

Inputs are the JSON files written by a config's ``histograms_json`` option
(see examples/config_compare_pass5_v9.yaml and config_compare_pass6dev_v1.yaml).
For every histogram present in both files (with identical binning):

  top     data yield per unit luminosity for both productions
  middle  ratio of those data yields (B / A)
  bottom  data / MC for each production (MC = sum of background samples)

Data are divided by each production's luminosity because the two data sets
cover different fractions of the same runs. MC is already lumi-scaled.

A summary figure and JSON collect, per observable: the B/A data-yield ratio
and, for each production, the data/MC total and the data/MC chi2/ndf.

Usage:
  python scripts/compare_passes.py \\
      plots/pass_compare/pass5_v9/histograms.json \\
      plots/pass_compare/pass6dev_v1/histograms.json \\
      --labels "pass5_v9" "pass6dev_v1" -o plots/pass_compare/comparison
"""
import argparse
import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from hpsplot.plotting.style import add_hps_label, set_hps_style

COLORS = ["#1f77b4", "#d62728"]


def load(path, region):
    with open(path) as f:
        d = json.load(f)
    lumi = d["luminosity"]
    samples = d["samples"]
    data = [s for s, c in samples.items() if c["sample_type"] == "data"]
    bkgs = [s for s, c in samples.items() if c["sample_type"] == "background"]
    if len(data) != 1:
        raise SystemExit(f"{path}: expected exactly one data sample, found {data}")
    res = d["results"][region]

    hists = {}
    for h in res[data[0]]:
        dh = res[data[0]][h]
        edges = np.array(dh["edges"])
        mc_c = np.zeros(len(edges) - 1)
        mc_e2 = np.zeros(len(edges) - 1)
        for b in bkgs:
            if h in res.get(b, {}):
                mc_c += np.array(res[b][h]["contents"])
                mc_e2 += np.array(res[b][h]["errors"]) ** 2
        hists[h] = {
            "edges": edges,
            "data": np.array(dh["contents"]),
            "data_err": np.array(dh["errors"]),
            "mc": mc_c,
            "mc_err": np.sqrt(mc_e2),
        }
    return lumi, hists, d["histograms"]


def safe_ratio(num, num_err, den, den_err):
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(den > 0, num / den, np.nan)
        rel = np.sqrt(np.where(num > 0, (num_err / np.where(num > 0, num, 1)) ** 2, 0)
                      + np.where(den > 0, (den_err / np.where(den > 0, den, 1)) ** 2, 0))
        err = np.where((den > 0) & (num > 0), r * rel, np.nan)
    return r, err


def chi2_ndf(a, a_err, b, b_err):
    var = a_err ** 2 + b_err ** 2
    m = var > 0
    if not np.any(m):
        return np.nan
    return float(np.sum((a[m] - b[m]) ** 2 / var[m]) / np.sum(m))


def plot_one(name, meta, A, B, lumis, labels, outdir, fmt):
    centers = 0.5 * (A["edges"][1:] + A["edges"][:-1])
    fig = plt.figure(figsize=(8, 10))
    gs = gridspec.GridSpec(3, 1, height_ratios=[3, 1.2, 1.2], hspace=0.06)
    ax = fig.add_subplot(gs[0])
    ax_r = fig.add_subplot(gs[1], sharex=ax)
    ax_dm = fig.add_subplot(gs[2], sharex=ax)

    for h, lumi, lab, col in zip((A, B), lumis, labels, COLORS):
        ax.errorbar(centers, h["data"] / lumi, yerr=h["data_err"] / lumi, fmt="o",
                    color=col, markersize=3.5, linewidth=1.0,
                    label=f"{lab} data ($L$ = {lumi:.4g})")
        r, e = safe_ratio(h["data"], h["data_err"], h["mc"], h["mc_err"])
        ax_dm.errorbar(centers, r, yerr=e, fmt="o", color=col, markersize=3.5, linewidth=1.0)

    r, e = safe_ratio(B["data"] / lumis[1], B["data_err"] / lumis[1],
                      A["data"] / lumis[0], A["data_err"] / lumis[0])
    ax_r.errorbar(centers, r, yerr=e, fmt="o", color="black", markersize=3.5, linewidth=1.0)

    ax.set_ylabel("Data / luminosity")
    # Headroom above the tallest point for the HPS label and legend
    if meta.get("log_y"):
        ax.set_yscale("log")
        ax.set_ylim(top=ax.get_ylim()[1] * 30)
    else:
        ax.set_ylim(bottom=0, top=ax.get_ylim()[1] * 1.3)
    ax.legend(loc="upper right", fontsize=11)
    add_hps_label(ax)

    # Pass/pass ratio can reach well above 2 where one production has acceptance
    # the other lacks; extend its range (up to 5) to keep those bins visible
    finite = r[np.isfinite(r)]
    r_hi = min(5.0, max(2.0, 1.1 * float(np.max(finite)))) if finite.size else 2.0
    for a, lab, lo, hi in ((ax_r, f"{labels[1]} /\n{labels[0]}", 0.0, r_hi),
                           (ax_dm, "Data / MC", 0.0, 2.0)):
        a.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
        a.set_ylim(lo, hi)
        a.set_ylabel(lab, fontsize=12)
    plt.setp(ax.get_xticklabels(), visible=False)
    plt.setp(ax_r.get_xticklabels(), visible=False)
    ax_dm.set_xlabel(meta.get("x_label") or name)

    fig.savefig(outdir / f"compare_{name}.{fmt}", bbox_inches="tight")
    plt.close(fig)


def plot_summary(summary, labels, outdir, fmt):
    names = list(summary)
    x = np.arange(len(names))
    fig, axes = plt.subplots(3, 1, figsize=(max(10, 0.28 * len(names)), 11), sharex=True)

    axes[0].plot(x, [summary[n]["data_yield_ratio"] for n in names], "o", color="black")
    axes[0].axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
    axes[0].set_ylabel(f"Data/$L$: {labels[1]} / {labels[0]}", fontsize=12)

    for i, (lab, col) in enumerate(zip(labels, COLORS)):
        axes[1].plot(x, [summary[n]["data_over_mc"][i] for n in names], "o",
                     color=col, label=lab)
        axes[2].plot(x, [summary[n]["chi2_ndf"][i] for n in names], "o", color=col, label=lab)
    axes[1].axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
    axes[1].set_ylabel("Data / MC (total)", fontsize=12)
    axes[1].legend(fontsize=11)
    axes[2].set_yscale("log")
    axes[2].set_ylabel(r"Data vs MC $\chi^2$/ndf", fontsize=12)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, rotation=90, fontsize=9)
    add_hps_label(axes[0])
    fig.savefig(outdir / f"summary.{fmt}", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("json_a", help="histograms JSON of production A (reference)")
    ap.add_argument("json_b", help="histograms JSON of production B")
    ap.add_argument("--labels", nargs=2, default=["A", "B"])
    ap.add_argument("--region", default="loose")
    ap.add_argument("-o", "--outdir", default="plots/pass_compare/comparison")
    ap.add_argument("--format", default="pdf")
    args = ap.parse_args()

    lumi_a, hists_a, meta = load(args.json_a, args.region)
    lumi_b, hists_b, _ = load(args.json_b, args.region)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    set_hps_style()

    summary = {}
    for name in [h for h in hists_a if h in hists_b]:
        A, B = hists_a[name], hists_b[name]
        if not np.allclose(A["edges"], B["edges"]):
            print(f"skip {name}: binning differs")
            continue
        plot_one(name, meta.get(name, {}), A, B, (lumi_a, lumi_b), args.labels,
                 outdir, args.format)
        summary[name] = {
            "data_yield_ratio": float((B["data"].sum() / lumi_b) / (A["data"].sum() / lumi_a)),
            "data_over_mc": [float(h["data"].sum() / h["mc"].sum()) if h["mc"].sum() > 0
                             else None for h in (A, B)],
            "chi2_ndf": [chi2_ndf(h["data"], h["data_err"], h["mc"], h["mc_err"])
                         for h in (A, B)],
        }
    only = sorted(set(hists_a) ^ set(hists_b))
    if only:
        print("not in both inputs:", ", ".join(only))

    plot_summary(summary, args.labels, outdir, args.format)
    with open(outdir / "summary.json", "w") as f:
        json.dump({"labels": args.labels, "luminosity": [lumi_a, lumi_b],
                   "observables": summary}, f, indent=2)

    print(f"luminosity: {args.labels[0]} = {lumi_a:.6g}, {args.labels[1]} = {lumi_b:.6g}")
    print(f"{'observable':28s} {'B/A data/L':>10s} {'D/MC '+args.labels[0]:>16s} "
          f"{'D/MC '+args.labels[1]:>16s} {'chi2 A':>9s} {'chi2 B':>9s}")
    for n, s in summary.items():
        dm = [f"{v:.3f}" if v is not None else "n/a" for v in s["data_over_mc"]]
        print(f"{n:28s} {s['data_yield_ratio']:10.3f} {dm[0]:>16s} {dm[1]:>16s} "
              f"{s['chi2_ndf'][0]:9.2f} {s['chi2_ndf'][1]:9.2f}")
    print(f"Saved {len(summary)} comparisons + summary to {outdir}")


if __name__ == "__main__":
    main()
