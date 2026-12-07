#!/usr/bin/env python
"""Overlay Majd's SIMP signal estimates onto the ABCD-styled scan plots.

Starting from the ABCD result JSONs (per region/bin), find the corresponding
signal yield in Majd's per-hit-category signal files and draw it on the same
ABCD-styled figure (obs points + ABCD band + ratio), for a few epsilon values
near the max-yield and the edge-of-acceptance (1e-4).

Mapping (see --note; the signal selection does NOT exactly match the v15_majd
ABCD selection, so this is a first-look overlay):
    ABCD  bin1  <->  signal_regionlo   (lower |z0| band)
    ABCD  bin2  <->  signal_regionhi   (upper |z0| band, unbounded)
    category parsed from the ABCD plot_name (abcd_L1L1_bin1 -> isL1L1, bin1)

Signal luminosity scaling is CONFIGURABLE via --signal-scale (the yields are
multiplied by it). The correct value (data_lumi / L_full_2021) can be plugged
in later; the applied scale is printed on the plot so it is never silently
wrong.

Usage:
  python scripts/overlay_signal_on_abcd.py \
      --abcd-dir plots/abcd_simps_v15_majd_10pc \
      --abcd-dir plots/abcd_simps_v15_majd_10pc_5mev \
      --signal-dir data/majd \
      --signal-scale 1.0 \
      --mass-max 0.250
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hpsplot.plotting.style import add_hps_label, set_hps_style

SIG_FILE = "results_is{cat}_MGFixedCut_epsgrid150_4pi.json"
# ABCD bin -> signal region key
BIN_TO_REGION = {"bin1": "signal_regionlo", "bin2": "signal_regionhi"}
# Majd's signal files are indexed by the dark-photon mass m_A', but the ABCD/data
# live in reconstructed e+e- mass. For SIMP: m_reco = (1.8/3.0) * m_A' (= the
# dark-vector/A' mass ratio vd_mass_ratio). The signal *yield* per mass point is
# unchanged; only its position on the mass axis is translated to reco.
RECO_OVER_AP = 1.8 / 3.0
SIG_COLORS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a",
              "#66a61e", "#e6ab02", "#a6761d", "#1f78b4"]


def load_abcd(json_path, mass_max):
    d = json.load(open(json_path))
    meta = d["meta"]
    regkey = next(iter(d["regions"]))
    ent = [e for e in d["regions"][regkey] if e["mass_GeV"] <= mass_max + 1e-9]
    m = np.array([e["mass_GeV"] for e in ent])
    na = np.array([e["n_a_obs"] for e in ent])
    na_err = np.array([e["n_a_obs_err"] for e in ent])
    bkg = np.array([e["bkg_est"] for e in ent])
    bkg_err = np.array([e["bkg_est_err"] for e in ent])
    return meta, regkey, m, na, na_err, bkg, bkg_err


def load_signal(signal_dir, cat):
    """Return (mass_grid_GeV, eps_grid, {region: 2D [n_eps, n_mass]})."""
    d = json.load(open(Path(signal_dir) / SIG_FILE.format(cat=cat)))
    meta = d["metadata"]
    mass_grid = np.array(meta["mass_grid_MeV"], dtype=float)
    eps_grid = np.array(meta["epsilon_grid"], dtype=float)
    Y = {k: np.full((len(eps_grid), len(mass_grid)), np.nan)
         for k in ("signal_regionlo", "signal_regionhi")}
    for pt in d["data"]:
        mi = int(np.argmin(np.abs(mass_grid - pt["mass_MeV"])))
        ei = int(np.argmin(np.abs(eps_grid - pt["epsilon"])))
        Y["signal_regionlo"][ei, mi] = pt["signal_regionlo"]
        Y["signal_regionhi"][ei, mi] = pt["signal_regionhi"]
    return mass_grid / 1000.0, eps_grid, Y


def pick_epsilons(eps_grid, yields_2d, n=3, user_eps=None):
    """Choose a few epsilon indices: edge (1e-4) + near max-yield."""
    if user_eps:
        return [int(np.argmin(np.abs(eps_grid - e))) for e in user_eps]
    total = np.nansum(yields_2d, axis=1)
    ei_max = int(np.argmax(total))
    ei_edge = 0  # eps_grid[0] == 1e-4
    if ei_max <= ei_edge:
        idxs = [ei_edge]
    else:
        # geometric spacing between edge and max
        targets = np.geomspace(eps_grid[ei_edge], eps_grid[ei_max], n)
        idxs = [int(np.argmin(np.abs(eps_grid - t))) for t in targets]
    # unique, preserve order
    seen, out = set(), []
    for i in idxs:
        if i not in seen:
            seen.add(i); out.append(i)
    return out


def parse_cat_bin(plot_name):
    m = re.search(r"abcd_(L\dL\d)_(bin\d)", plot_name)
    if not m:
        return None, None
    return m.group(1), m.group(2)


def make_overlay(abcd_json, signal_dir, out_pdf, mass_max, scale, user_eps, note,
                 data_lumi=None, reco_over_ap=RECO_OVER_AP, n_eps=6):
    meta, regkey, m, na, na_err, bkg, bkg_err = load_abcd(abcd_json, mass_max)
    cat, binname = parse_cat_bin(meta["plot_name"])
    if cat is None:
        print(f"  skip {abcd_json.name}: cannot parse category/bin")
        return False
    region_key = BIN_TO_REGION.get(binname)
    mass_grid, eps_grid, Y = load_signal(signal_dir, cat)
    # Translate the signal mass axis from m_A' to reconstructed mass so it shares
    # the ABCD/data x-axis. Yields are untouched.
    mass_grid = reco_over_ap * mass_grid
    yields_2d = Y[region_key]

    eps_idxs = pick_epsilons(eps_grid, yields_2d, n=n_eps, user_eps=user_eps)

    fig, (ax, ax_r) = plt.subplots(
        2, 1, figsize=(10, 8),
        gridspec_kw={"height_ratios": [3, 1]}, sharex=True,
    )
    fig.subplots_adjust(hspace=0.05)
    lumi_show = data_lumi if data_lumi is not None else meta["luminosity_pb"]
    add_hps_label(ax, lumi=lumi_show,
                  extra_lines=[f"{regkey} {binname}"])

    # ABCD obs + estimate
    h_data = ax.errorbar(m, na, yerr=na_err, fmt="o", color="black",
                         markersize=4, zorder=5)
    h_abcd, = ax.step(m, bkg, where="mid", color="red", lw=2, ls="--")
    ax.fill_between(m, bkg - bkg_err, bkg + bkg_err, step="mid",
                    color="red", alpha=0.10)

    # signal overlays (interp 25 MeV grid onto ABCD mass axis, within signal range)
    m_valid = (m >= mass_grid.min()) & (m <= mass_grid.max())
    sig_handles, sig_labels = [], []
    for c, ei in enumerate(eps_idxs):
        yg = yields_2d[ei]
        good = ~np.isnan(yg)
        y_interp = np.full_like(m, np.nan)
        y_interp[m_valid] = np.interp(m[m_valid], mass_grid[good], yg[good])
        y_scaled = y_interp * scale
        h, = ax.plot(m, y_scaled, lw=2, color=SIG_COLORS[c % len(SIG_COLORS)])
        sig_handles.append(h)
        sig_labels.append(fr"SIMP $\varepsilon$={eps_grid[ei]:.2e}")

    sr = meta.get("sr_sigmas")
    sr_txt = f"{sr:g}" if sr is not None else "?"
    ax.set_ylabel(fr"Window-summed events (${sr_txt}\,\sigma$)")
    ax.set_yscale("log")
    ax.set_ylim(bottom=0.1)
    ylo, yhi = ax.get_ylim()
    ax.set_ylim(ylo, yhi * 10)

    # Two legends: Data (top) + ABCD (below) on the left; signals in one column
    # to their right.
    from matplotlib.legend import Legend
    leg_sig = ax.legend(sig_handles, sig_labels, loc="upper right",
                        bbox_to_anchor=(0.995, 0.99), fontsize=8,
                        framealpha=0.9, handlelength=1.6, borderaxespad=0.3)
    ax.add_artist(leg_sig)
    leg_db = Legend(ax, [h_data, h_abcd], ["Data (obs.)", "ABCD est."],
                    loc="upper right", bbox_to_anchor=(0.72, 0.99), fontsize=8,
                    framealpha=0.9, handlelength=1.6, borderaxespad=0.3)
    ax.add_artist(leg_db)

    # scale + mass-translation annotation
    ax.text(0.05, 0.02,
            f"signal $\\times$ {scale:g};  "
            fr"$m_{{\rm reco}}={reco_over_ap:.3g}\,m_{{A'}}$",
            transform=ax.transAxes, fontsize=7, color="gray", va="bottom")

    # ratio: ABCD / obs (unchanged from base ABCD plot)
    ax_r.axhline(1.0, color="gray", lw=1)
    valid = na > 0
    ratio = np.where(valid, bkg / na, np.nan)
    ratio_err = np.where(valid, bkg_err / na, np.nan)
    ax_r.errorbar(m, ratio, yerr=ratio_err, fmt="o", color="red",
                  markersize=3, lw=1)
    ax_r.set_xlabel(r"$m_{e^+e^-}$ [GeV]")
    ax_r.set_ylabel("ABCD / Obs.")
    ax_r.set_ylim(0, 3)
    ax_r.set_xlim(m.min(), m.max())

    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    used = ", ".join(f"{eps_grid[i]:.2e}" for i in eps_idxs)
    print(f"  {abcd_json.name}: cat={cat} {binname}->{region_key}  eps=[{used}]  -> {out_pdf.name}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--abcd-dir", action="append", required=True,
                    help="Directory with results_*.json (repeatable for 1mev + 5mev).")
    ap.add_argument("--signal-dir", default="data/majd")
    ap.add_argument("--mass-max", type=float, default=0.250)
    ap.add_argument("--signal-scale", type=float, default=1.0,
                    help="Multiply signal yields by this (data_lumi / L_full). "
                         "Placeholder until the real full-2021 lumi is known.")
    ap.add_argument("--epsilons", default=None,
                    help="Comma-separated epsilon values to plot (default: auto "
                         "= 1e-4 edge + geometric steps to the max-yield epsilon).")
    ap.add_argument("--n-eps", type=int, default=6,
                    help="Number of auto-picked SIMP epsilon curves (ignored when "
                         "--epsilons is given). Default 6.")
    ap.add_argument("--data-lumi", type=float, default=None,
                    help="Luminosity (pb^-1) shown in the HPS label. Overrides "
                         "the JSON's luminosity_pb (e.g. 18.0109).")
    ap.add_argument("--out-subdir", default="signal_overlay")
    ap.add_argument("--reco-over-ap", type=float, default=RECO_OVER_AP,
                    help="m_reco / m_A' ratio for translating the signal mass axis "
                         "onto reconstructed mass (default 1.8/3.0 = SIMP vd/A' ratio).")
    ap.add_argument("--note", default="selection approx; scale placeholder")
    args = ap.parse_args()

    set_hps_style()
    user_eps = ([float(x) for x in args.epsilons.split(",")]
                if args.epsilons else None)

    total = 0
    for adir in args.abcd_dir:
        adir = Path(adir)
        outdir = adir / args.out_subdir
        outdir.mkdir(parents=True, exist_ok=True)
        jsons = sorted(adir.glob("results_*.json"))
        print(f"[{adir}]  signal_scale={args.signal_scale:g}  ({len(jsons)} ABCD json)")
        for jf in jsons:
            name = jf.stem.replace("results_", "abcd_")
            out_pdf = outdir / f"{name}_signal_overlay.pdf"
            if make_overlay(jf, args.signal_dir, out_pdf, args.mass_max,
                            args.signal_scale, user_eps, args.note,
                            data_lumi=args.data_lumi,
                            reco_over_ap=args.reco_over_ap,
                            n_eps=args.n_eps):
                total += 1
    print(f"Done: {total} overlay PDFs written.")


if __name__ == "__main__":
    main()
