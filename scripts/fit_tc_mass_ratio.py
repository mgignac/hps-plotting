#!/usr/bin/env python3
"""Fit the data/MC ratio of the TC vertex mass with the lowest-order adequate polynomial.

Data: pass5 prompt (TargetConstrainedV0Vertices_KF) preselection, selected runs from the 1% sample.
MC: tritrig + WAB, each lumi-scaled (xsec * L / N_gen, per-event "weight").

The ratio is fitted (weighted least squares, stat. errors of data and MC) with polynomials of
increasing order. The lowest order is kept once the fit is acceptable (chi2 p-value) and the next
order does not improve it significantly (F-test). Optionally the ratio is shape-only (data and MC
normalised to unit area); the overall normalisation is then reported separately.

Output: a JSON with the coefficients (in mass [GeV]) and covariance, and a PDF with the ratio
and the fits.
"""
import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import uproot
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "/sdf/data/hps/physics2021/preselection/pass6dev/v1"
LUMI_FILE = "/sdf/data/hps/physics2021/data/recon/pass5_v9/merged/merge-batch-1/lumi.txt"
MASS = "vertex./vertex.invM_"


def read_lumi(path):
    lumi = {}
    for line in open(path):
        f = line.split()
        if len(f) >= 5 and f[0].isdigit() and f[4] != "N/A":
            lumi[int(f[0])] = float(f[4])
    return lumi


def load(files, weight=False):
    m, w = [], []
    for f in files:
        t = uproot.open(f)["preselection"]
        a = t.arrays([MASS] + (["weight"] if weight else []), library="np")
        m.append(a[MASS])
        w.append(a["weight"] if weight else np.ones_like(a[MASS]))
    return np.concatenate(m), np.concatenate(w)


def mc_hist(sample, lumi, bins):
    d = f"{BASE}/{sample}"
    s = json.load(open(f"{d}/summary.json"))["summary"]
    scale = s["cross_section"] * lumi / (s["total_input_files"] * s["n_events_per_file"])
    m, w = load(sorted(glob.glob(f"{d}/*.root")), weight=True)
    w = w * scale
    h, _ = np.histogram(m, bins, weights=w)
    e2, _ = np.histogram(m, bins, weights=w ** 2)
    return h, e2


def polyfit(x, y, e, order):
    """Weighted least squares; returns coefficients (lowest order first), covariance, chi2."""
    A = np.vander(x, order + 1, increasing=True)
    W = 1.0 / e ** 2
    cov = np.linalg.inv(A.T @ (A * W[:, None]))
    c = cov @ (A.T @ (W * y))
    chi2 = float(np.sum(((y - A @ c) / e) ** 2))
    return c, cov, chi2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data_1pc_tc")
    ap.add_argument("--mc", nargs="+", default=["tritrig_tc_smeared", "wab_tc_smeared"])
    ap.add_argument("--runs", nargs="+", type=int,
                    default=[14185, 14231, 14345, 14460, 14536, 14707, 14751])
    ap.add_argument("--min", type=float, default=0.04, help="fit range low edge [GeV]")
    ap.add_argument("--max", type=float, default=0.24, help="fit range high edge [GeV]")
    ap.add_argument("--bins", type=int, default=50)
    ap.add_argument("--max-order", type=int, default=6)
    ap.add_argument("--shape-only", action="store_true", help="normalise data and MC to unit area")
    ap.add_argument("--pmin", type=float, default=0.05, help="min chi2 p-value to accept a fit")
    ap.add_argument("--out", default="plots/prompt_tc_pass5/mass_ratio_fit")
    args = ap.parse_args()

    bins = np.linspace(args.min, args.max, args.bins + 1)
    x = 0.5 * (bins[1:] + bins[:-1])
    lumi_by_run = read_lumi(LUMI_FILE)

    # data, per run (for the shape-stability check) and summed
    dfiles = {r: sorted(glob.glob(f"{BASE}/{args.data_dir}/merged_hps_0{r}_*.root")) for r in args.runs}
    hd_run = {r: np.histogram(load(f)[0], bins)[0].astype(float) for r, f in dfiles.items()}
    hd = sum(hd_run.values())
    lumi = sum(lumi_by_run[r] for r in args.runs)

    hm, em2 = np.zeros(args.bins), np.zeros(args.bins)
    for s in args.mc:
        h, e2 = mc_hist(s, lumi, bins)
        hm += h
        em2 += e2

    norm = hd.sum() / hm.sum()
    print(f"runs {args.runs}  lumi {lumi:.5f}  data {hd.sum():.0f}  MC {hm.sum():.0f}  data/MC {norm:.4f}")

    if args.shape_only:
        sd, sm = hd.sum(), hm.sum()
    else:
        sd, sm = 1.0, 1.0
    ok = (hd > 0) & (hm > 0)
    r = (hd / sd) / (hm / sm)
    er = r * np.sqrt(1.0 / np.where(hd > 0, hd, 1) + em2 / np.where(hm > 0, hm, 1) ** 2)
    xf, rf, ef = x[ok], r[ok], er[ok]

    fits = []
    print(f"{'order':>5} {'chi2':>9} {'ndf':>4} {'chi2/ndf':>9} {'p':>9} {'F-test p (vs prev)':>19}")
    for n in range(args.max_order + 1):
        c, cov, chi2 = polyfit(xf, rf, ef, n)
        ndf = len(xf) - (n + 1)
        p = stats.chi2.sf(chi2, ndf)
        fp = None
        if fits:
            c2p, ndfp = fits[-1]["chi2"], fits[-1]["ndf"]
            F = (c2p - chi2) / (chi2 / ndf)
            fp = stats.f.sf(F, 1, ndf)
        fits.append(dict(order=n, coeffs=c.tolist(), cov=cov.tolist(), chi2=chi2, ndf=ndf, p=p, ftest_p=fp))
        print(f"{n:>5} {chi2:9.1f} {ndf:4d} {chi2/ndf:9.2f} {p:9.3g} {'' if fp is None else f'{fp:19.3g}'}")

    # lowest order with acceptable p; failing that, the lowest order after which the next
    # order is no longer a significant improvement (F-test p > 0.05)
    chosen = next((f for f in fits if f["p"] >= args.pmin), None)
    reason = f"chi2 p >= {args.pmin}"
    if chosen is None:
        chosen = next((fits[i] for i in range(len(fits) - 1) if fits[i + 1]["ftest_p"] > 0.05), fits[-1])
        reason = "no order reaches the p-value; next order not significant by F-test"
    print(f"chosen order {chosen['order']} ({reason})  coeffs {np.array(chosen['coeffs'])}")

    # per-run shape stability: each run's shape-only ratio vs the chosen (shape-normalised) fit
    print("per-run shape check (shape-only ratio / chosen fit, chi2/ndf):")
    fitshape = np.polynomial.polynomial.polyval(xf, chosen["coeffs"])
    if not args.shape_only:
        fitshape = fitshape / np.average(fitshape, weights=hm[ok])
    for run, h in hd_run.items():
        rr = (h / h.sum()) / (hm / hm.sum())
        ee = rr * np.sqrt(1.0 / np.where(h > 0, h, 1) + em2 / np.where(hm > 0, hm, 1) ** 2)
        g = ok & (h > 0)
        s = np.sum(rr[g] * fitshape[g[ok]] / ee[g] ** 2) / np.sum(fitshape[g[ok]] ** 2 / ee[g] ** 2)
        c2 = np.sum(((rr[g] - s * fitshape[g[ok]]) / ee[g]) ** 2)
        print(f"  {run}  norm {h.sum() / (hm.sum() * lumi_by_run[run] / lumi):.3f}  shape chi2/ndf {c2:.1f}/{g.sum() - 1}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(variable=MASS, units="GeV", fit_range=[args.min, args.max], runs=args.runs,
                   shape_only=args.shape_only, data_over_mc_norm=norm,
                   chosen_order=chosen["order"], chosen_reason=reason,
                   correction="sum_i coeffs[i] * m^i  (data/MC; multiply MC by this)",
                   fits=fits), open(f"{out}.json", "w"), indent=1)

    fig, (a0, a1) = plt.subplots(2, 1, figsize=(7, 7), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    a0.errorbar(xf, rf, ef, fmt="ko", ms=3, label="data / MC")
    xx = np.linspace(args.min, args.max, 400)
    for f in fits[: min(len(fits), chosen["order"] + 2)]:
        lw = 2.5 if f is chosen else 1.0
        a0.plot(xx, np.polynomial.polynomial.polyval(xx, f["coeffs"]), lw=lw,
                label=f"order {f['order']}: $\\chi^2$/ndf = {f['chi2']:.0f}/{f['ndf']}")
    a0.set_ylabel("data / MC" + (" (shape)" if args.shape_only else ""))
    a0.legend(fontsize=8)
    a0.set_title(f"TC vertex mass, runs {','.join(map(str, args.runs))}", fontsize=9)
    pull = (rf - np.polynomial.polynomial.polyval(xf, chosen["coeffs"])) / ef
    a1.axhline(0, color="gray", lw=0.8)
    a1.plot(xf, pull, "ko", ms=3)
    a1.set_ylabel(f"pull (order {chosen['order']})")
    a1.set_xlabel("$m_{vtx}$ (TC) [GeV]")
    fig.tight_layout()
    fig.savefig(f"{out}.pdf")
    print(f"wrote {out}.json, {out}.pdf")


if __name__ == "__main__":
    main()
