#!/usr/bin/env python3
"""Fit free tritrig and WAB normalisations to the e-/e+ momentum spectra (truth_origin_breakdown hists.npz).

Templates: tritrig = sum of all tritrig categories, WAB = sum of all WAB categories (per track, per variable).
chi2 = sum (d - a*T - b*W)^2 / (d + a^2 e2_T + b^2 e2_W) over bins with d >= --min-count.
Fits: pos_p alone, ele_p alone, and both jointly (same a, b: they are the same events).
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def templates(z, track, var):
    T = W = eT = eW = 0
    for k in z.files:
        if not k.startswith(f"mc__{track}__") or not k.endswith(f"__{var}__h"):
            continue
        cat = k.split("__")[2]
        h, e2 = z[k], z[k[:-3] + "__e2"]
        if cat.startswith("tritrig"):
            T, eT = T + h, eT + e2
        elif cat.startswith("WAB"):
            W, eW = W + h, eW + e2
    return np.asarray(T), np.asarray(W), np.asarray(eT), np.asarray(eW)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="plots/sliced_vs_nominal/truth_origin_m105")
    ap.add_argument("--min-count", type=float, default=100)
    args = ap.parse_args()
    z = np.load(Path(args.dir) / "hists.npz")
    spec = {"pos_p": ("pos", "pos_p"), "ele_p": ("ele", "ele_p")}
    H = {}
    for key, (t, v) in spec.items():
        d = z[f"data__{v}"]
        T, W, eT, eW = templates(z, t, v)
        good = d >= args.min_count
        H[key] = (z[f"bins__{v}"], d, T, W, eT, eW, good)

    def chi2(p, keys):
        a, b = p
        c = 0.0
        for k in keys:
            _, d, T, W, eT, eW, g = H[k]
            m = a * T + b * W
            c += np.sum(((d - m) ** 2 / (d + a * a * eT + b * b * eW))[g])
        return c

    fits = {"pos_p": ["pos_p"], "ele_p": ["ele_p"], "joint": ["pos_p", "ele_p"]}
    res = {}
    lines = []
    for name, keys in fits.items():
        ndf = sum(int(H[k][6].sum()) for k in keys) - 2
        c0 = chi2((1, 1), keys)
        r = minimize(chi2, (1.0, 1.0), args=(keys,), method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-4))
        # errors from the numerical Hessian (chi2 = -2 lnL up to a constant)
        eps = 1e-3
        hess = np.zeros((2, 2))
        for i in range(2):
            for j in range(2):
                pp = np.array(r.x, float)
                def f(di, dj):
                    q = pp.copy(); q[i] += di; q[j] += dj
                    return chi2(q, keys)
                hess[i, j] = (f(eps, eps) - f(eps, -eps) - f(-eps, eps) + f(-eps, -eps)) / (4 * eps * eps)
        cov = np.linalg.inv(hess / 2)
        err = np.sqrt(np.diag(cov))
        res[name] = (r.x, err, r.fun, c0, ndf)
        lines.append(f"{name:6s}: tritrig x {r.x[0]:.3f} +/- {err[0]:.3f}, WAB x {r.x[1]:.3f} +/- {err[1]:.3f}, "
                     f"corr {cov[0, 1] / err[0] / err[1]:+.2f} | chi2/ndf {r.fun:.0f}/{ndf} = {r.fun / ndf:.1f}  (nominal 1,1: {c0 / (ndf + 2):.1f})")
    print("\n".join(lines))

    fig, axs = plt.subplots(2, 2, figsize=(12, 7), sharex="col", gridspec_kw=dict(height_ratios=[2, 1]))
    for col, k in enumerate(("ele_p", "pos_p")):
        b, d, T, W, eT, eW, g = H[k]
        x = 0.5 * (b[1:] + b[:-1])
        ax, rx = axs[0, col], axs[1, col]
        ax.errorbar(x, d, np.sqrt(d), fmt="ko", ms=3, label="data")
        for name, c, ls in (("nominal", "gray", "-"), ("pos_p", "tab:orange", "--"), ("ele_p", "tab:green", "--"), ("joint", "tab:red", "-")):
            a_, b_ = (1, 1) if name == "nominal" else res[name][0]
            m = a_ * T + b_ * W
            lab = "MC (1, 1)" if name == "nominal" else f"fit to {name}: ({a_:.2f}, {b_:.2f})"
            ax.stairs(m, b, color=c, ls=ls, lw=1.4, label=lab)
            rx.plot(x[g], (d / m)[g], "o", color=c, ms=3)
        a_, b_ = res["joint"][0]
        ax.stairs(b_ * W, b, color="tab:red", lw=0.8, ls=":", label="joint fit: WAB part")
        rx.axhline(1, color="gray", lw=0.8)
        rx.set_ylim(0.5, 1.5)
        rx.grid(axis="y", alpha=0.3)
        rx.set_ylabel("data / model")
        rx.set_xlabel(r"$p_{e^-}$ [GeV]" if k == "ele_p" else r"$p_{e^+}$ [GeV]")
        ax.legend(fontsize=7)
        ax.set_title(f"{k}: free tritrig and WAB normalisations ($m_{{vtx}}\\geq$105 MeV)", fontsize=9)
    fig.tight_layout()
    fig.savefig(Path(args.dir) / "template_fit_ele_pos_p.pdf")
    (Path(args.dir) / "template_fit.txt").write_text("\n".join(lines) + "\n")
    print(f"wrote {args.dir}/template_fit_ele_pos_p.pdf")


if __name__ == "__main__":
    main()
