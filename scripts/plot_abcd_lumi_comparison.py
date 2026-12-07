#!/usr/bin/env python3
"""
Plot ABCD background estimates for 1% and 10% datasets side-by-side.

Three series per x-bin:
  - 1% obs × lumi scale         (observed in 1%, scaled to 10% luminosity)
  - 1% ABCD × lumi scale        (1% background estimate, scaled to 10% lumi)
  - 10% ABCD (blinded)          (direct background estimate from 10% data)

One figure per mass point (80 / 120 / 180 MeV).
Skips entries where JSON files are not yet available.

Usage:
    python scripts/plot_abcd_lumi_comparison.py
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── constants ──────────────────────────────────────────────────────────────────
L_1PC  = 1.6694   # pb-1
L_10PC = 18.01    # pb-1
SCALE  = L_10PC / L_1PC   # ≈ 10.788

DIR_1PC  = "plots/abcd_simps_v11_1pc_fixed_mass"
DIR_10PC = "plots/abcd_simps_v11_10pc_fixed_mass"
OUT_DIR  = "plots/abcd_lumi_comparison"

MASSES  = [80, 120, 180]
REGIONS = ["L1L1", "L1L2", "L2L2"]
ZCUTS   = ["high", "low"]

# ── helpers ────────────────────────────────────────────────────────────────────

def load(path, region):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        d = json.load(f)
    entries = d.get("regions", {}).get(region)
    if not entries:
        return None
    return entries[0]


def fmt_label(region, zcut):
    zmap = {"high": "hi-z", "low": "lo-z"}
    return f"{region}\n{zmap[zcut]}"


# ── plotting ───────────────────────────────────────────────────────────────────

def make_plot(mass_mev):
    labels, x_pos = [], []
    obs_v,  obs_e  = [], []   # 1% obs × scale
    bkg1_v, bkg1_e = [], []   # 1% ABCD × scale
    bkg10_v,bkg10_e= [], []   # 10% ABCD

    for region in REGIONS:
        for zcut in ZCUTS:
            key = f"{mass_mev}mev_{region}_{zcut}"
            d1  = load(f"{DIR_1PC}/results_{key}.json",  region)
            d10 = load(f"{DIR_10PC}/results_{key}.json", region)

            labels.append(fmt_label(region, zcut))

            # 1% observed scaled
            if d1 is not None:
                obs_v.append(d1["n_a_obs"]     * SCALE)
                obs_e.append(d1["n_a_obs_err"] * SCALE)
            else:
                obs_v.append(np.nan); obs_e.append(0)

            # 1% ABCD scaled
            if d1 is not None:
                bkg1_v.append(d1["bkg_est"]     * SCALE)
                bkg1_e.append(d1["bkg_est_err"] * SCALE)
            else:
                bkg1_v.append(np.nan); bkg1_e.append(0)

            # 10% ABCD
            if d10 is not None:
                bkg10_v.append(d10["bkg_est"])
                bkg10_e.append(d10["bkg_est_err"])
            else:
                bkg10_v.append(np.nan); bkg10_e.append(0)

    n = len(labels)
    xs = np.arange(n)
    w  = 0.22   # horizontal offset between series

    fig, ax = plt.subplots(figsize=(10, 5))

    kw = dict(linestyle="none", capsize=4, markersize=7)

    ax.errorbar(xs - w, obs_v,  yerr=obs_e,
                fmt="o", color="steelblue",
                label=f"Obs. 1%  × {SCALE:.2f}  (scaled to {L_10PC:.1f} pb$^{{-1}}$)",
                **kw)
    ax.errorbar(xs,     bkg1_v, yerr=bkg1_e,
                fmt="s", color="darkorange",
                label=f"ABCD 1%  × {SCALE:.2f}  (scaled to {L_10PC:.1f} pb$^{{-1}}$)",
                **kw)
    ax.errorbar(xs + w, bkg10_v,yerr=bkg10_e,
                fmt="^", color="firebrick",
                label=f"ABCD 10%  ({L_10PC:.1f} pb$^{{-1}}$, blinded)",
                **kw)

    # shaded region separators
    for i in range(0, n, 2):
        if i % 4 == 0:
            ax.axvspan(i - 0.5, i + 1.5, color="0.93", zorder=0)

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylabel("Events")
    ax.set_title(f"ABCD comparison — $m_{{A'}}$ = {mass_mev} MeV  "
                 f"(all values projected to $\\mathcal{{L}}$ = {L_10PC:.1f} pb$^{{-1}}$)")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_yscale("log")
    ax.set_ylim(bottom=0.1)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # region label bands
    for i, region in enumerate(REGIONS):
        cx = i * 2 + 0.5
        ax.text(cx, ax.get_ylim()[0] * 1.3, region,
                ha="center", va="bottom", fontsize=9,
                fontweight="bold", color="0.4")

    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    out = f"{OUT_DIR}/abcd_comparison_{mass_mev}mev.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


# ── main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    for mass in MASSES:
        out = make_plot(mass)
        print(f"Saved: {out}")
