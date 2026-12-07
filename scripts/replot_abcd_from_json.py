#!/usr/bin/env python
"""Re-plot ABCD results from saved JSON, capped at a chosen mass, without
reloading the (expensive) ROOT data.

Reproduces the main ABCD scan plot and the integrated-summary bar for each
``results_*.json`` written by hpsplot's ABCD renderer. The JSON stores, per
mass hypothesis, the observed N_A, the ABCD background estimate, and the window
half-width (``signal_window_GeV``), which is everything the plotting math needs.

Usage:
    python scripts/replot_abcd_from_json.py <dir_with_results_*.json> \
        [--mass-max 0.250] [--out SUBDIR] [--data-label LABEL]
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hpsplot.plotting.style import add_hps_label, set_hps_style


def _arrays(entries):
    m      = np.array([e["mass_GeV"]        for e in entries])
    na     = np.array([e["n_a_obs"]         for e in entries])
    na_err = np.array([e["n_a_obs_err"]     for e in entries])
    bkg    = np.array([e["bkg_est"]         for e in entries])
    bkg_err= np.array([e["bkg_est_err"]     for e in entries])
    hw     = np.array([e["signal_window_GeV"] for e in entries])
    return m, na, na_err, bkg, bkg_err, hw


def plot_main(entries, region_label, lumi, out_pdf, data_label, x_label, log_y):
    m, na, na_err, bkg, bkg_err, _ = _arrays(entries)

    fig, (ax, ax_r) = plt.subplots(
        2, 1, figsize=(10, 8),
        gridspec_kw={"height_ratios": [3, 1]}, sharex=True,
    )
    fig.subplots_adjust(hspace=0.05)
    add_hps_label(ax, lumi=lumi, extra_lines=[region_label])

    # observed N_A
    ax.errorbar(m, na, yerr=na_err, fmt="o", color="black",
                label=f"{data_label} (obs.)", markersize=4, zorder=5)
    # ABCD estimate band
    ax.step(m, bkg, where="mid", color="red", lw=2, ls="--",
            label=f"ABCD ({data_label})")
    ax.fill_between(m, bkg - bkg_err, bkg + bkg_err,
                    step="mid", color="red", alpha=0.10)

    ax.set_ylabel("Events")
    if log_y:
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.1)
    ylo, yhi = ax.get_ylim()
    ax.set_ylim(ylo, yhi * (10 if log_y else 1.5))
    ax.legend(fontsize=9, loc="upper right")

    # ratio panel: ABCD / obs.
    ax_r.axhline(1.0, color="gray", lw=1)
    valid     = na > 0
    ratio     = np.where(valid, bkg / na, np.nan)
    ratio_err = np.where(valid, bkg_err / na, np.nan)
    ax_r.errorbar(m, ratio, yerr=ratio_err, fmt="o", color="red",
                  markersize=3, lw=1, label=f"ABCD({data_label}) / obs.")
    ax_r.set_xlabel(x_label)
    ax_r.set_ylabel("ABCD / Obs.")
    ax_r.set_ylim(0, 3)
    ax_r.set_xlim(m.min(), m.max())
    ax_r.legend(fontsize=9, loc="upper right")

    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_summary(entries, region_label, lumi, out_pdf, data_label, step):
    """Single integrated bar (obs vs ABCD) for this region, deweighting the
    sliding window by dw = step / (2*hw) just like _integrate_region."""
    m, na, na_err, bkg, bkg_err, hw = _arrays(entries)
    dw = step / (2.0 * hw)
    obs_tot     = float(np.sum(na * dw))
    obs_tot_err = float(np.sqrt(np.sum((na_err * dw) ** 2)))
    bkg_tot     = float(np.sum(bkg * dw))
    bkg_tot_err = float(np.sqrt(np.sum((bkg_err * dw) ** 2)))

    fig, (ax, ax_r) = plt.subplots(
        2, 1, figsize=(6, 7),
        gridspec_kw={"height_ratios": [3, 1]}, sharex=True,
    )
    fig.subplots_adjust(hspace=0.05)
    add_hps_label(ax, lumi=lumi)

    x = np.array([0.0])
    bw = 0.3
    ax.bar(x + bw / 2, [bkg_tot], width=bw, color="red", alpha=0.0,
           edgecolor="red", hatch="//", label="ABCD estimate", zorder=2)
    ax.errorbar(x + bw / 2, [bkg_tot], yerr=[bkg_tot_err],
                fmt="none", color="red", capsize=4, zorder=3)
    ax.errorbar(x, [obs_tot], yerr=[obs_tot_err], fmt="o", color="black",
                markersize=6, label="Data (obs.)", zorder=4)
    ax.set_ylabel("Events (integrated)")
    ax.set_yscale("log")
    ax.set_ylim(bottom=0.1)
    ylo, yhi = ax.get_ylim()
    ax.set_ylim(ylo, yhi * 10)
    ax.legend(fontsize=10)

    ax_r.axhline(1.0, color="gray", lw=1, ls="--")
    r  = bkg_tot / obs_tot if obs_tot > 0 else np.nan
    re = bkg_tot_err / obs_tot if obs_tot > 0 else np.nan
    ax_r.errorbar(x, [r], yerr=[re], fmt="o", color="red", markersize=5,
                  label="ABCD / obs.")
    ax_r.set_xticks(x)
    ax_r.set_xticklabels([region_label], rotation=15, ha="right")
    ax_r.set_ylabel("ABCD / Obs.")
    ax_r.set_ylim(0, 3)
    ax_r.legend(fontsize=9)

    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    return obs_tot, obs_tot_err, bkg_tot, bkg_tot_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--mass-max", type=float, default=0.250)
    ap.add_argument("--out", default="replot_250mev")
    ap.add_argument("--data-label", default="Data (2021, 10%, v11)")
    ap.add_argument("--x-label", default=r"$m_{e^+e^-}$ [GeV]")
    args = ap.parse_args()

    set_hps_style()
    rdir = Path(args.results_dir)
    outdir = rdir / args.out
    outdir.mkdir(parents=True, exist_ok=True)

    jsons = sorted(rdir.glob("results_*.json"))
    if not jsons:
        raise SystemExit(f"No results_*.json in {rdir}")

    print(f"Capping at {args.mass_max*1000:.0f} MeV; writing to {outdir}")
    for jf in jsons:
        d = json.load(open(jf))
        meta = d["meta"]
        lumi = meta["luminosity_pb"]
        plot_name = meta["plot_name"]
        for regkey, entries in d["regions"].items():
            kept = [e for e in entries if e["mass_GeV"] <= args.mass_max + 1e-9]
            if not kept:
                print(f"  {jf.name} [{regkey}]: no entries <= mass-max, skip")
                continue
            # infer scan step from spacing (fallback 0.001)
            ms = sorted(e["mass_GeV"] for e in entries)
            step = round(ms[1] - ms[0], 6) if len(ms) > 1 else 0.001

            main_pdf = outdir / f"{plot_name}_{regkey}.pdf"
            plot_main(kept, regkey, lumi, main_pdf, args.data_label,
                      args.x_label, log_y=True)
            sum_pdf = outdir / f"{plot_name}_summary.pdf"
            o, oe, b, be = plot_summary(kept, regkey, lumi, sum_pdf,
                                        args.data_label, step)
            print(f"  {plot_name} [{regkey}]: {len(kept)}/{len(entries)} bins  "
                  f"integ obs={o:.0f}±{oe:.0f}  ABCD={b:.0f}±{be:.0f}  "
                  f"-> {main_pdf.name}, {sum_pdf.name}")


if __name__ == "__main__":
    main()
