"""Overlay ABCD background estimate vs mass for 2.7sigma and 6.5sigma sidebands.

Reads the results_*.json produced by the two runs and draws, per region, the
per-mass bkg_est with error bands plus the observed N_A, for direct comparison.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from hpsplot.plotting.style import set_hps_style, add_hps_label

set_hps_style()

RUNS = {
    "6.5$\\sigma$ sideband": ("plots/abcd_simps_v11_10pc_inclusive_opt6126", "firebrick"),
    "2.7$\\sigma$ sideband": ("plots/abcd_simps_v11_10pc_inclusive_opt6126_sb2p7", "royalblue"),
}
CUTS = {
    "cut0p24": "L1L1, $\\min|y_0| > 0.24$",
    "cut0p32": "L1L1, $\\min|y_0| > 0.32$",
}
OUTDIR = Path("plots/sb_compare")
OUTDIR.mkdir(parents=True, exist_ok=True)


def load(path, cut):
    d = json.load(open(f"{path}/results_L1L1_{cut}.json"))
    pts = d["regions"]["L1L1"]
    m = np.array([p["mass_GeV"] for p in pts])
    bkg = np.array([p["bkg_est"] for p in pts])
    err = np.array([p["bkg_est_err"] for p in pts])
    na = np.array([p["n_a_obs"] for p in pts])
    naerr = np.array([p["n_a_obs_err"] for p in pts])
    return m, bkg, err, na, naerr


for cut, title in CUTS.items():
    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(8, 8), sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
    )

    ref_m = ref_bkg = None
    for label, (path, color) in RUNS.items():
        m, bkg, err, na, naerr = load(path, cut)
        ax.plot(m, bkg, color=color, lw=1.5, label=f"{label} bkg est.")
        ax.fill_between(m, bkg - err, bkg + err, color=color, alpha=0.25, lw=0)
        if "6.5" in label:
            ref_m, ref_bkg = m, bkg

    # observed N_A is identical between runs; draw once from the last load
    ax.plot(m, na, "k.", ms=4, label="Observed $N_A$")

    ax.set_yscale("log")
    ax.set_ylabel("Background estimate / events")
    ax.set_title(title)
    ax.legend(loc="upper right")
    add_hps_label(ax)

    # ratio panel: 2.7sigma / 6.5sigma
    m2, bkg2, _, _, _ = load(RUNS["2.7$\\sigma$ sideband"][0], cut)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(ref_bkg > 0, bkg2 / ref_bkg, np.nan)
    axr.plot(m2, ratio, color="royalblue", lw=1.2)
    axr.axhline(1.0, color="gray", ls="--", lw=0.8)
    axr.set_ylim(0.5, 1.5)
    axr.set_ylabel("2.7$\\sigma$ / 6.5$\\sigma$")
    axr.set_xlabel("$m_{e^+e^-}$ [GeV]")

    out = OUTDIR / f"sb_compare_{cut}.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")
