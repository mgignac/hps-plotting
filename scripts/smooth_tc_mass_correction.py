#!/usr/bin/env python3
"""Data/MC correction of the TC vertex mass against SMOOTHED MC templates.

Step 1: each MC sample (unit event weights) is fitted in fine bins with
        f(m) = exp(sum_k a_k T_k(u)),  u = 2 (m - lo) / (hi - lo) - 1  (Chebyshev T_k),
        by a binned Poisson likelihood. The order is raised until one more term no longer
        improves 2*NLL by more than --lrt (default 3.84, i.e. p = 0.05 for 1 dof).
Step 2: smooth MC = sum over samples of the fitted density x lumi scale (xsec * L / N_gen).
Step 3: data / smooth MC is fitted with polynomials in m (data errors only); the order is
        chosen the same way (F-test between successive orders, p > 0.05 stops).

Outputs: <out>.json (template coefficients, smooth templates, data, correction fits) and
<out>_templates.pdf, <out>_correction.pdf.
"""
import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev as C
from scipy import optimize, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dump_tc_mass_json import load, read_lumi, BASE, LUMI_FILE  # noqa: E402


def fit_template(m, lo, hi, nbins, max_order, lrt):
    edges = np.linspace(lo, hi, nbins + 1)
    n, _ = np.histogram(m, edges)
    # integrate the density over each bin with Gauss-Legendre points
    gx, gw = np.polynomial.legendre.leggauss(6)
    half = 0.5 * (edges[1:] - edges[:-1])
    mid = 0.5 * (edges[1:] + edges[:-1])
    pts = mid[:, None] + half[:, None] * gx[None, :]
    upts = 2 * (pts - lo) / (hi - lo) - 1

    def mu(a):
        return (np.exp(C.chebval(upts, a)) * gw[None, :]).sum(1) * half

    def nll(a):
        lam = mu(a)
        return np.sum(lam - n * np.log(lam))

    results = []
    a = np.array([np.log(n.mean() / (hi - lo) * nbins / nbins / np.mean(2 * half))])
    for order in range(0, max_order + 1):
        if order > 0:
            a = np.append(a, 0.0)
        r = optimize.minimize(nll, a, method="BFGS", options=dict(maxiter=20000, gtol=1e-6))
        a = r.x
        lam = mu(a)
        dev = 2 * np.sum(lam - n + np.where(n > 0, n * np.log(np.where(n > 0, n, 1) / lam), 0))
        results.append(dict(order=order, coeffs=a.tolist(), nll=float(r.fun), deviance=float(dev),
                            ndf=int(nbins - order - 1)))
    chosen = results[-1]
    for i in range(len(results) - 1):
        if 2 * (results[i]["nll"] - results[i + 1]["nll"]) < lrt:
            # the next term is not significant; also require the one after to be non-significant
            if i + 2 >= len(results) or 2 * (results[i]["nll"] - results[i + 2]["nll"]) < 2 * lrt:
                chosen = results[i]
                break
    return dict(edges=edges, counts=n, fits=results, chosen=chosen,
                expected=mu(np.array(chosen["coeffs"])))


def density(coeffs, lo, hi, m):
    return np.exp(C.chebval(2 * (np.asarray(m) - lo) / (hi - lo) - 1, coeffs))


def integrate(coeffs, lo, hi, edges):
    gx, gw = np.polynomial.legendre.leggauss(6)
    half = 0.5 * (edges[1:] - edges[:-1])
    mid = 0.5 * (edges[1:] + edges[:-1])
    pts = mid[:, None] + half[:, None] * gx[None, :]
    return (density(coeffs, lo, hi, pts) * gw[None, :]).sum(1) * half


def polyfit(x, y, e, order):
    A = np.vander(x, order + 1, increasing=True)
    W = 1.0 / e ** 2
    cov = np.linalg.inv(A.T @ (A * W[:, None]))
    c = cov @ (A.T @ (W * y))
    return c, cov, float(np.sum(((y - A @ c) / e) ** 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data_1pc_tc")
    ap.add_argument("--mc", nargs="+", default=["tritrig_tc_smeared", "wab_tc_smeared"])
    ap.add_argument("--min", type=float, default=0.045)
    ap.add_argument("--max", type=float, default=0.245)
    ap.add_argument("--template-bins", type=int, default=200, help="bins for the template fits")
    ap.add_argument("--max-template-order", type=int, default=20)
    ap.add_argument("--bin-width", type=float, default=0.004, help="bin width of the correction fit [GeV]")
    ap.add_argument("--max-order", type=int, default=8)
    ap.add_argument("--lrt", type=float, default=3.84)
    ap.add_argument("--psum-min", type=float, default=None, help="extra cut psum > X [GeV]")
    ap.add_argument("--xlabel", default="$m_{vtx}$ (TC) [GeV]")
    ap.add_argument("--out", default="plots/prompt_tc_pass5/full1pc/smooth/tc_mass_smooth")
    args = ap.parse_args()
    lo, hi = args.min, args.max
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    lumi_by_run = read_lumi(LUMI_FILE)
    dfiles = sorted(glob.glob(f"{BASE}/{args.data_dir}/*.root"))
    runs = sorted({int(re.search(r"hps_0*(\d+)_", f).group(1)) for f in dfiles})
    lumi = sum(lumi_by_run[r] for r in runs)
    dm, _ = load(dfiles, psum_min=args.psum_min)

    # ---- step 1: smooth templates ----
    templates = {}
    fig, axs = plt.subplots(2, len(args.mc), figsize=(6 * len(args.mc), 6), sharex=True,
                            gridspec_kw=dict(height_ratios=[2, 1]), squeeze=False)
    for j, s in enumerate(args.mc):
        d = f"{BASE}/{s}"
        summ = json.load(open(f"{d}/summary.json"))["summary"]
        scale = summ["cross_section"] * lumi / (summ["total_input_files"] * summ["n_events_per_file"])
        m, w = load(sorted(glob.glob(f"{d}/*.root")), weight=True, psum_min=args.psum_min)
        if not np.all(w == 1):
            raise SystemExit(f"{s}: non-unit event weights; the Poisson template fit assumes unit weights")
        m = m[(m >= lo) & (m < hi)]
        t = fit_template(m, lo, hi, args.template_bins, args.max_template_order, args.lrt)
        ch = t["chosen"]
        pull = (t["counts"] - t["expected"]) / np.sqrt(t["expected"])
        p = stats.chi2.sf(ch["deviance"], ch["ndf"])
        print(f"{s}: {len(m)} events, scale {scale:.2f}; template order {ch['order']}, "
              f"deviance {ch['deviance']:.1f}/{ch['ndf']} (p = {p:.2f})")
        for f in t["fits"]:
            print(f"   order {f['order']:2d}  2NLL {2 * f['nll']:.2f}  deviance {f['deviance']:.1f}/{f['ndf']}")
        templates[s] = dict(scale=scale, n_events=int(len(m)), order=ch["order"], coeffs=ch["coeffs"],
                            deviance=ch["deviance"], ndf=ch["ndf"], p=p,
                            all_orders=[dict(order=f["order"], two_nll=2 * f["nll"], deviance=f["deviance"])
                                        for f in t["fits"]])
        x = 0.5 * (t["edges"][1:] + t["edges"][:-1])
        axs[0, j].errorbar(x, t["counts"], np.sqrt(t["counts"]), fmt="k.", ms=2)
        axs[0, j].plot(x, t["expected"], "r-", lw=1.5, label=f"exp(Cheb{ch['order']})")
        axs[0, j].set_title(f"{s} ({len(m)} events)", fontsize=9)
        axs[0, j].legend(fontsize=8)
        axs[1, j].plot(x, pull, "k.", ms=2)
        axs[1, j].axhline(0, color="gray", lw=0.8)
        axs[1, j].set_ylim(-4, 4)
        axs[1, j].set_ylabel("pull")
        axs[1, j].set_xlabel(args.xlabel)
    fig.tight_layout()
    fig.savefig(f"{out}_templates.pdf")

    # ---- step 2/3: correction against smooth MC ----
    nb = int(round((hi - lo) / args.bin_width))
    edges = np.linspace(lo, lo + nb * args.bin_width, nb + 1)
    x = 0.5 * (edges[1:] + edges[:-1])
    hd, _ = np.histogram(dm, edges)
    smooth = {s: t["scale"] * integrate(t["coeffs"], lo, hi, edges) for s, t in templates.items()}
    hm = sum(smooth.values())
    r = hd / hm
    er = np.sqrt(hd) / hm
    print(f"lumi {lumi:.5f}  data {hd.sum()}  smooth MC {hm.sum():.0f}  data/MC {hd.sum() / hm.sum():.4f}")

    fits = []
    print(f"{'order':>5} {'chi2':>9} {'ndf':>4} {'p':>9} {'F-test p':>9}")
    for n in range(args.max_order + 1):
        c, cov, chi2 = polyfit(x, r, er, n)
        ndf = len(x) - n - 1
        fp = None
        if fits:
            F = (fits[-1]["chi2"] - chi2) / (chi2 / ndf)
            fp = float(stats.f.sf(F, 1, ndf))
        fits.append(dict(order=n, coeffs=c.tolist(), cov=cov.tolist(), chi2=chi2, ndf=ndf,
                         p=float(stats.chi2.sf(chi2, ndf)), ftest_p=fp))
        print(f"{n:>5} {chi2:9.1f} {ndf:4d} {fits[-1]['p']:9.3g} {'' if fp is None else f'{fp:9.3g}'}")
    # lowest order after which the next two orders are not significant improvements
    chosen = fits[-1]
    for i in range(len(fits) - 2):
        if fits[i + 1]["ftest_p"] > 0.05 and fits[i + 2]["ftest_p"] > 0.05:
            chosen = fits[i]
            break
    print(f"chosen correction order {chosen['order']}: chi2/ndf {chosen['chi2']:.1f}/{chosen['ndf']}"
          f" (p = {chosen['p']:.3g}), coeffs {np.round(chosen['coeffs'], 5).tolist()}")

    fig, axs = plt.subplots(3, 1, figsize=(7, 9), sharex=True, gridspec_kw=dict(height_ratios=[2, 1, 1]))
    axs[0].errorbar(x, r, er, fmt="ko", ms=3, label="data / smooth MC")
    xx = np.linspace(lo, hi, 400)
    for f in fits[1:min(len(fits), chosen["order"] + 2)]:
        axs[0].plot(xx, np.polynomial.polynomial.polyval(xx, f["coeffs"]), lw=2.5 if f is chosen else 1,
                    label=f"order {f['order']}: $\\chi^2$/ndf = {f['chi2']:.0f}/{f['ndf']}")
    axs[0].legend(fontsize=8)
    axs[0].set_ylabel("data / smooth MC")
    for ax, f, lab in ((axs[1], fits[1], "order 1"), (axs[2], chosen, f"order {chosen['order']}")):
        res = r / np.polynomial.polynomial.polyval(x, f["coeffs"])
        ax.errorbar(x, res, er / np.polynomial.polynomial.polyval(x, f["coeffs"]), fmt="ko", ms=3)
        ax.axhline(1, color="gray", lw=0.8)
        ax.fill_between(x, 0.99, 1.01, color="0.9")
        ax.set_ylim(0.95, 1.05)
        ax.set_ylabel(f"after {lab}")
    axs[2].set_xlabel(args.xlabel)
    fig.tight_layout()
    fig.savefig(f"{out}_correction.pdf")

    json.dump(dict(description="TC vertex mass data/MC correction against smoothed MC templates "
                               "(exp-Chebyshev fits per sample); see scripts/smooth_tc_mass_correction.py",
                   variable="vertex./vertex.invM_", units="GeV", range=[lo, hi],
                   luminosity_pb=lumi, runs=runs,
                   templates={s: dict(t, form="dN/dm = exp(sum_k coeffs[k] T_k(u)), u = 2(m-lo)/(hi-lo)-1, "
                                              "unscaled MC events per GeV; multiply by scale for data lumi")
                              for s, t in templates.items()},
                   bin_edges=edges.tolist(), data=hd.tolist(),
                   smooth_mc={s: v.tolist() for s, v in smooth.items()}, smooth_mc_total=hm.tolist(),
                   correction=dict(form="data/MC = sum_i coeffs[i] m^i", chosen_order=chosen["order"],
                                   fits=fits)),
              open(f"{out}.json", "w"), indent=1)
    print(f"wrote {out}.json, {out}_templates.pdf, {out}_correction.pdf")


if __name__ == "__main__":
    main()
