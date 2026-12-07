#!/usr/bin/env python
"""Plot fitted peak mean - expected mass vs A' mass from overlay fit results.

Reads the JSON written by an overlay plot's ``fit.json_output`` (Gaussian core
fits, mu/sigma in MeV). The expected mass is parsed from each sample's input
path (``.../ap<M>MeV``), and samples are grouped into productions by the
directory above the mass directory (e.g. ap_signal_prompt_smeared).

Usage:
  python scripts/plot_mass_fit_summary.py \
      plots/v16_prompt_vs_prompt_dis_mass/mass_fits.json [-o OUT.pdf]
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from hpsplot.plotting.style import add_hps_label, set_hps_style

MASS_RE = re.compile(r"ap(\d+(?:\.\d+)?)MeV")
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]


def parse_sample(directory):
    """Return (production, expected mass [MeV]) from a sample directory."""
    if isinstance(directory, list):
        directory = directory[0]
    parts = Path(directory).parts
    for i, part in enumerate(parts):
        m = MASS_RE.fullmatch(part)
        if m:
            return parts[i - 1], float(m.group(1))
    raise ValueError(f"no ap<M>MeV component in {directory}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("json", help="fit results JSON from overlay fit.json_output")
    ap.add_argument("-o", "--output", default=None,
                    help="output file (default: mass_fit_summary.pdf next to the JSON)")
    ap.add_argument("--sigma", action="store_true",
                    help="add a lower panel with the fitted core width sigma vs mass")
    args = ap.parse_args()

    with open(args.json) as f:
        fits = json.load(f)

    # production -> list of (mass, mu - mass, mu_err, sigma, sigma_err)
    points = defaultdict(list)
    for key, records in fits.items():
        for sample, rec in records.items():
            prod, mass = parse_sample(rec["directory"])
            mu = rec["params"]["mu"]
            sig = rec["params"]["sigma"]
            points[prod].append((mass, mu["value"] - mass, mu["error"],
                                 sig["value"], sig["error"]))

    set_hps_style()
    if args.sigma:
        fig, (ax, ax_sig) = plt.subplots(2, 1, figsize=(8, 9), sharex=True,
                                         gridspec_kw={"height_ratios": [3, 2], "hspace": 0.05})
    else:
        fig, ax = plt.subplots(figsize=(8, 6))
    for i, (prod, pts) in enumerate(points.items()):
        pts.sort()
        masses, bias, err, sig, sig_err = zip(*pts)
        color = COLORS[i % len(COLORS)]
        ax.errorbar(masses, bias, yerr=err, fmt="o-", color=color,
                    label=prod,
                    markersize=5, linewidth=1.2)
        if args.sigma:
            ax_sig.errorbar(masses, sig, yerr=sig_err, fmt="o-", color=color,
                            markersize=5, linewidth=1.2)
        for m, b, s in zip(masses, bias, sig):
            print(f"{prod:35s} m = {m:6.1f} MeV  mu - m = {b:+.2f} MeV  sigma = {s:.2f} MeV")

    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    if args.sigma:
        ax_sig.set_xlabel("$m_{A'}$ [MeV]")
        ax_sig.set_ylabel(r"$\sigma_{fit}$ [MeV]")
    else:
        ax.set_xlabel("$m_{A'}$ [MeV]")
    ax.set_ylabel(r"$\mu_{fit} - m_{A'}$ [MeV]")
    ax.legend(loc="lower left")
    add_hps_label(ax)

    out = Path(args.output) if args.output else Path(args.json).with_name("mass_fit_summary.pdf")
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
