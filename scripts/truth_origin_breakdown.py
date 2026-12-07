#!/usr/bin/env python3
"""Truth-origin breakdown of the e- and e+ tracks in the stitched mass-sliced MC, against data.

Uses the per-track truth branches of PreselectAndCategorize2021 (<t>_truth_pdg, _mom_pdg, _gen_status,
_rank). Only the sliced samples carry them, so by default the comparison is restricted to
m_vtx >= --mmin (105 MeV) where tritrig and WAB are both fully sliced.

Categories (track t = ele or pos):
  tritrig: generator lepton (linked) | no truth link (pulser overlay / fake) | other (GEANT secondary)
           (the tritrig record has no recoil / pair labels: all leptons hang off a dummy 623)
  WAB:     e-: generator recoil e- (GenStatus 1, pdg 11) | conversion (e+ or e- from the photon) | no link | other
           e+: conversion e+ | no link | other
RAD (separate figure, not stacked; RAD is a subset of tritrig): radiative-pair e- (isRadEle) vs recoil e- (other
generator e-) vs no link, as a fraction of the stitched tritrig in each bin.
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import uproot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lhe_slice_weights import SliceWeights, SLICE_BRANCH  # noqa: E402
from compare_sliced_nominal import PIECES, BASE  # noqa: E402
from dump_tc_mass_json import read_lumi, LUMI_FILE  # noqa: E402
from data_mc_sliced_many import V, read, DATA_DIR  # noqa: E402

PLOT_VARS = ["ele_p", "pos_p", "p_asym", "psum", "vtx_mass", "ele_tanlambda", "pos_tanlambda"]
TRUTH = [f"{t}_truth_{k}" for t in ("ele", "pos") for k in ("pdg", "mom_pdg", "gen_status", "rank")]


def categories(proc, a, t):
    """dict name -> boolean mask for track t in process proc."""
    pdg, mom, gs = a[f"{t}_truth_pdg"], a[f"{t}_truth_mom_pdg"], a[f"{t}_truth_gen_status"]
    nolink = gs < 0
    sign = 11 if t == "ele" else -11
    if proc == "tritrig":
        gen = (gs == 1) & (pdg == sign)
        return {"tritrig: generator lepton": gen, "tritrig: no truth link": nolink,
                "tritrig: other": ~gen & ~nolink}
    if proc == "wab":
        conv = (np.abs(pdg) == 11) & ((mom == 22) | ((gs == 1) & (pdg == -11)) | ((gs == 0) & (mom == 22)))
        if t == "ele":
            rec = (gs == 1) & (pdg == 11) & (mom == 622)
            conv = conv & ~rec
            return {"WAB: recoil e-": rec, "WAB: conversion": conv, "WAB: no truth link": nolink,
                    "WAB: other": ~rec & ~conv & ~nolink}
        return {"WAB: conversion": conv, "WAB: no truth link": nolink, "WAB: other": ~conv & ~nolink}
    if proc == "rad":
        if t != "ele":
            return {}
        # isRadEle takes the pair parent from the generator positron (622 or 623 depending on the production)
        pair = a["isRadEle"].astype(bool)
        recoil = ~pair & (pdg == 11) & (gs == 1)
        return {"RAD: radiative-pair e-": pair, "RAD: recoil e-": recoil, "RAD: no truth link": nolink,
                "RAD: other": ~pair & ~recoil & ~nolink}
    raise ValueError(proc)


COLORS = {"tritrig: generator lepton": "#4C72B0", "tritrig: no truth link": "#8FB3E0", "tritrig: other": "#2B3F66",
          "WAB: recoil e-": "#DD8452", "WAB: conversion": "#F2B880", "WAB: no truth link": "#C44E52", "WAB: other": "#7A3B1E",
          "RAD: radiative-pair e-": "#55A868", "RAD: recoil e-": "#C44E52", "RAD: no truth link": "#8172B3", "RAD: other": "#937860"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mmin", type=float, default=0.105, help="m_vtx lower cut [GeV] (sliced WAB valid above 105 MeV)")
    ap.add_argument("--psum-min", type=float, default=None)
    ap.add_argument("--out", default="plots/sliced_vs_nominal/truth_origin")
    args = ap.parse_args()
    tag = f"_m{1e3 * args.mmin:.0f}" + (f"_psum{args.psum_min:g}" if args.psum_min else "")
    out = Path(args.out + tag)
    out.mkdir(parents=True, exist_ok=True)
    need = sorted({b for n in PLOT_VARS for b in V[n][0]} | {"psum", "vertex./vertex.invM_", "run_number"})

    def sel(a):
        k = a["vertex./vertex.invM_"] >= args.mmin
        if args.psum_min is not None:
            k &= a["psum"] > args.psum_min
        return k

    def bins(n):
        _, _, nb, lo, hi, *_ = V[n]
        return np.linspace(lo, hi, nb + 1)

    def h(a, n, w, k):
        _, fn, nb, lo, hi, *_ = V[n]
        x = np.clip(fn(a)[k], lo, hi - 1e-9 * (hi - lo))
        return np.histogram(x, bins(n), weights=w[k])[0], np.histogram(x, bins(n), weights=w[k] ** 2)[0]

    lumi_tab = read_lumi(LUMI_FILE)
    D = {n: 0 for n in PLOT_VARS}
    runs = set()
    for f in sorted(glob.glob(f"{DATA_DIR}/*.root")):
        a = read(f, need)
        k = sel(a) & np.isin(a["run_number"], list(lumi_tab))
        runs |= set(np.unique(a["run_number"][k]).tolist())
        for n in PLOT_VARS:
            D[n] = D[n] + h(a, n, np.ones(len(k)), k)[0]
    L = sum(lumi_tab[r] for r in runs)
    print(f"data lumi {L:.4f} pb^-1, {int(D['psum'].sum())} events", flush=True)

    sw = SliceWeights()
    M = {t: {} for t in ("ele", "pos")}  # track -> category -> var -> (h, e2)
    tot = {}  # var -> (h, e2) total tritrig (for RAD fractions)
    for proc in ("tritrig", "wab", "rad"):
        sb = SLICE_BRANCH[proc]
        for f in sum([sorted(glob.glob(f"{BASE}/lhe_slices_3pt74_v1/displaced/{proc}_{p}/*.root")) for p in PIECES[proc]], []):
            a = read(f, need + [sb] + TRUTH + ["isRadEle"])
            if "ele_truth_pdg" not in a:
                sys.exit(f"{f} has no truth-origin branches; rerun the sliced jobs with the current hpstr")
            w = np.nan_to_num(sw.weight(proc, a[sb])) * L
            k = sel(a)
            for t in ("ele", "pos"):
                for c, m in categories(proc, a, t).items():
                    for n in PLOT_VARS:
                        hh, ee = h(a, n, w, k & m)
                        o = M[t].setdefault(c, {}).setdefault(n, [0, 0])
                        o[0] = o[0] + hh
                        o[1] = o[1] + ee
            if proc == "tritrig":
                for n in PLOT_VARS:
                    hh, ee = h(a, n, w, k)
                    o = tot.setdefault(n, [0, 0])
                    o[0] = o[0] + hh
                    o[1] = o[1] + ee
        print(f"filled {proc}", flush=True)

    lines = []
    with PdfPages(out / "truth_origin.pdf") as pdf:
        for t in ("ele", "pos"):
            stack_cats = [c for c in M[t] if not c.startswith("RAD")]
            for n in PLOT_VARS:
                b = bins(n)
                x = 0.5 * (b[1:] + b[:-1])
                lab, logy = V[n][5], V[n][6]
                fig, axs = plt.subplots(3, 1, figsize=(7, 9), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1.2, 1.0]))
                cum = np.zeros(len(x))
                mc_tot = sum(M[t][c][n][0] for c in stack_cats)
                mc_e2 = sum(M[t][c][n][1] for c in stack_cats)
                for c in stack_cats:
                    hh = M[t][c][n][0]
                    if hh.sum() <= 0:
                        continue
                    axs[0].stairs(cum + hh, b, baseline=cum, fill=True, color=COLORS[c], alpha=0.85,
                                  label=f"{c} ({hh.sum() / mc_tot.sum():.1%})")
                    axs[1].stairs(hh / np.where(mc_tot > 0, mc_tot, 1), b, color=COLORS[c], lw=1.5)
                    cum = cum + hh
                d = D[n]
                axs[0].errorbar(x, d, np.sqrt(d), fmt="ko", ms=3, label="data")
                axs[0].set_title(f"{t} track origin, sliced MC, $m_{{vtx}}\\geq${1e3 * args.mmin:.0f} MeV"
                                 + (f", psum>{args.psum_min:g}" if args.psum_min else "") + f"   data/MC = {d.sum() / mc_tot.sum():.3f}", fontsize=9)
                axs[0].legend(fontsize=7)
                axs[0].set_ylabel("Events / bin")
                if logy:
                    axs[0].set_yscale("log")
                axs[1].set_ylabel("category fraction")
                axs[1].set_ylim(0, 1)
                ok = (mc_tot > 0) & (d > 0)
                r = np.where(ok, d / np.where(ok, mc_tot, 1), np.nan)
                er = np.where(ok, r * np.sqrt(1 / np.where(ok, d, 1) + mc_e2 / np.where(ok, mc_tot, 1) ** 2), np.nan)
                axs[2].errorbar(x, r, er, fmt="ko", ms=3)
                axs[2].axhline(1, color="gray", lw=0.8)
                axs[2].set_ylim(0.5, 1.5)
                axs[2].grid(axis="y", alpha=0.3)
                axs[2].set_ylabel("data / MC")
                axs[2].set_xlabel(lab)
                fig.tight_layout()
                pdf.savefig(fig)
                fig.savefig(out / f"{t}_origin_{n}.pdf")
                plt.close(fig)
                if n in ("ele_p", "pos_p"):
                    lines.append(f"{t} track, {n}: " + ", ".join(f"{c} {M[t][c][n][0].sum() / mc_tot.sum():.3f}"
                                                                for c in stack_cats if M[t][c][n][0].sum() > 0))
        # RAD electron origin as a fraction of the tritrig yield
        for n in ("ele_p", "pos_p", "p_asym", "vtx_mass"):
            b = bins(n)
            x = 0.5 * (b[1:] + b[:-1])
            fig, ax = plt.subplots(figsize=(7, 5))
            tt = tot[n][0]
            for c in [c for c in M["ele"] if c.startswith("RAD")]:
                hh, ee = M["ele"][c][n]
                f_ = np.where(tt > 0, hh / np.where(tt > 0, tt, 1), np.nan)
                ef = np.where(tt > 0, np.sqrt(ee) / np.where(tt > 0, tt, 1), np.nan)
                ax.errorbar(x, f_, ef, fmt="o", ms=3, color=COLORS[c], label=f"{c} (int. {hh.sum() / tt.sum():.3f})")
            ax.set_ylabel("RAD category / tritrig (stitched)")
            ax.set_xlabel(V[n][5])
            ax.set_ylim(0, None)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
            ax.set_title(f"RAD electron origin vs {n}, $m_{{vtx}}\\geq${1e3 * args.mmin:.0f} MeV"
                         + (f", psum>{args.psum_min:g}" if args.psum_min else ""), fontsize=9)
            fig.tight_layout()
            pdf.savefig(fig)
            fig.savefig(out / f"rad_origin_{n}.pdf")
            plt.close(fig)
    # histograms for template fits: data, and per track/category/variable MC sum w and sum w^2
    arrs = {f"data__{n}": D[n] for n in PLOT_VARS}
    arrs.update({f"bins__{n}": bins(n) for n in PLOT_VARS})
    for t in M:
        for c in M[t]:
            for n in M[t][c]:
                arrs[f"mc__{t}__{c}__{n}__h"] = np.asarray(M[t][c][n][0], float)
                arrs[f"mc__{t}__{c}__{n}__e2"] = np.asarray(M[t][c][n][1], float)
    np.savez(out / "hists.npz", lumi=L, **arrs)
    txt = "\n".join(lines)
    print(txt)
    (out / "summary.txt").write_text(txt + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
