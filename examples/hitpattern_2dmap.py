#!/usr/bin/env python
"""2D (phi0, tanLambda) maps of FEE momentum RESOLUTION and MEAN for one
SVT hit_pattern category.

For a chosen hit_pattern value it slices tracks in (phi0, tanLambda) with the
usual non-uniform edges, fits the FEE momentum in each cell (data and MC,
reusing the package iterative Gaussian fit), and draws two rows of maps:
  row 1 (resolution): sigma/mu data, sigma/mu MC, relative smearing
  row 2 (mean/scale): <p> data, <p> MC, <p>_data - <p>_MC
plus an N_data panel.  This shows how BOTH the resolution and the momentum scale
depend on phi0 and tanLambda for that pattern.

Default pattern is 16127 = "13h -L5A" (full minus L5 sensor A), the first bin of
the hit-pattern summary plot, at 3.74 GeV.

Run (3.74, -L5A):  python examples/hitpattern_2dmap.py
Run (1.92, full):  python examples/hitpattern_2dmap.py --pattern 16383 \
    --data-dir /sdf/data/hps/physics2021/fee_ana/v4/1p92/data \
    --mc-dir   /sdf/data/hps/physics2021/fee_ana/v4/1p92/beam \
    --beam 1.92 --pmin 0.5 --pmax 3.0 --fit 1.2 2.6 \
    --out-dir plots/track_smearing_hitpattern_2dmap_1p92
"""
import argparse, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hpsplot.plotting.smearing import (_iterative_gauss_fit, _draw_map,
                                        _draw_fit_on_ax)
from hpsplot.plotting.style import set_hps_style, add_hps_label

TREE = "tracks"
SIGMA_RANGE = 1.5
X_EDGES = np.array([-0.10, -0.04, 0.0, 0.04, 0.08, 0.12, 0.20])   # phi0
Y_EDGES = np.array([-0.06, -0.03, -0.012, 0.012, 0.03, 0.06])     # tanLambda
BR = ["hit_pattern", "track./track.phi0_", "track./track.tan_lambda_",
      "track./track.px_", "track./track.py_", "track./track.pz_",
      "track./track.chi2_"]
MIN_CELL = 40  # require at least this many tracks in a cell to attempt a fit


def decode(pattern):
    if pattern == 16383:
        return "full (14/14)"
    missing = [b for b in range(14) if not (pattern >> b) & 1]
    nh = bin(pattern & 0x3FFF).count("1")
    tags = [f"L{b // 2 + 1}{'A' if b % 2 == 0 else 'B'}" for b in missing]
    return f"{nh}h -" + ",".join(tags)


def load(directory, pattern):
    import uproot
    files = sorted(glob.glob(directory + "/*.root"))
    phi, tanl, p = [], [], []
    for fn in files:
        a = uproot.open(fn)[TREE].arrays(BR, library="np")
        sel = (a["track./track.chi2_"] > 0) & (a["hit_pattern"] == pattern)
        phi.append(a["track./track.phi0_"][sel])
        tanl.append(a["track./track.tan_lambda_"][sel])
        p.append(np.sqrt(a["track./track.px_"][sel] ** 2
                         + a["track./track.py_"][sel] ** 2
                         + a["track./track.pz_"][sel] ** 2))
    return np.concatenate(phi), np.concatenate(tanl), np.concatenate(p)


def cell_fits(phi, tanl, p, nbins, pmin, pmax, fit_range):
    """Return (sigma_over_mu, mu, n) grids plus a per-cell dict.

    cells[(i, j)] = dict(centers, contents, errors, fit) where fit is the
    (mu, sigma, mu_err, sigma_err) tuple from _iterative_gauss_fit (or None).
    """
    nx, ny = len(X_EDGES) - 1, len(Y_EDGES) - 1
    som = np.full((nx, ny), np.nan)
    mu = np.full((nx, ny), np.nan)
    ncell = np.zeros((nx, ny), dtype=int)
    cells = {}
    ix = np.digitize(phi, X_EDGES) - 1
    iy = np.digitize(tanl, Y_EDGES) - 1
    for i in range(nx):
        for j in range(ny):
            m = (ix == i) & (iy == j)
            n = int(m.sum())
            ncell[i, j] = n
            if n < MIN_CELL:
                continue
            contents, edges = np.histogram(p[m], bins=nbins, range=(pmin, pmax))
            centers = 0.5 * (edges[:-1] + edges[1:])
            errors = np.sqrt(contents.astype(float))
            res = _iterative_gauss_fit(centers, contents.astype(float), errors,
                                       sigma_range=SIGMA_RANGE, fit_range=fit_range)
            cells[(i, j)] = dict(centers=centers, contents=contents.astype(float),
                                 errors=errors, fit=res)
            if res is None:
                continue
            m_, s_, _, _ = res
            if m_ <= 0:
                continue
            mu[i, j] = m_
            som[i, j] = s_ / m_
    return som, mu, ncell, cells


def _rel_sigma(fit):
    """(sigma/mu, err) from a fit tuple, or (nan, nan)."""
    if fit is None or fit[0] <= 0:
        return np.nan, np.nan
    mu_, s_, mue_, se_ = fit
    rel = s_ / mu_
    rel_e = rel * np.sqrt((se_ / s_) ** 2 + (mue_ / mu_) ** 2)
    return rel, rel_e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", type=int, default=16127)
    ap.add_argument("--data-dir", default="/sdf/data/hps/physics2021/fee_ana/v4/3p74/data")
    ap.add_argument("--mc-dir",   default="/sdf/data/hps/physics2021/fee_ana/v4/3p74/beam")
    ap.add_argument("--out-dir",  default="plots/track_smearing_hitpattern_2dmap")
    ap.add_argument("--beam", type=float, default=3.74)
    ap.add_argument("--pmin", type=float, default=2.0)
    ap.add_argument("--pmax", type=float, default=6.0)
    ap.add_argument("--fit", type=float, nargs=2, default=[2.2, 5.2])
    ap.add_argument("--nbins", type=int, default=50)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    fit_range = (args.fit[0], args.fit[1])
    lab = decode(args.pattern)

    print(f"Pattern {args.pattern} ({lab}) @ {args.beam} GeV")
    print("Loading data ...")
    dphi, dtanl, dp = load(args.data_dir, args.pattern)
    print(f"  data tracks: {len(dp)}")
    print("Loading MC ...")
    mphi, mtanl, mp = load(args.mc_dir, args.pattern)
    print(f"  MC tracks:   {len(mp)}")

    som_d, mu_d, n_d, cells_d = cell_fits(dphi, dtanl, dp, args.nbins, args.pmin, args.pmax, fit_range)
    som_m, mu_m, n_m, cells_m = cell_fits(mphi, mtanl, mp, args.nbins, args.pmin, args.pmax, fit_range)
    smear = np.sqrt(np.clip(som_d ** 2 - som_m ** 2, 0, None))
    smear[np.isnan(som_d) | np.isnan(som_m)] = np.nan
    dmu = mu_d - mu_m

    # shared color scale for the two sigma/mu panels
    som_vals = np.concatenate([som_d[np.isfinite(som_d)], som_m[np.isfinite(som_m)]])
    svmin, svmax = (np.percentile(som_vals, 2), np.percentile(som_vals, 98)) if som_vals.size else (0, 1)
    mu_vals = np.concatenate([mu_d[np.isfinite(mu_d)], mu_m[np.isfinite(mu_m)]])
    mvmin, mvmax = (np.percentile(mu_vals, 2), np.percentile(mu_vals, 98)) if mu_vals.size else (0, 1)

    set_hps_style()
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    xl, yl = r"$\phi_0$", r"tan$\lambda$"

    m1 = _draw_map(axes[0, 0], X_EDGES, Y_EDGES, som_d, xl, yl,
                   r"$\sigma_p/\langle p\rangle$ Data", "viridis", svmin, svmax)
    fig.colorbar(m1, ax=axes[0, 0])
    m2 = _draw_map(axes[0, 1], X_EDGES, Y_EDGES, som_m, xl, yl,
                   r"$\sigma_p/\langle p\rangle$ MC", "viridis", svmin, svmax)
    fig.colorbar(m2, ax=axes[0, 1])
    m3 = _draw_map(axes[0, 2], X_EDGES, Y_EDGES, smear, xl, yl,
                   r"Rel. smearing $\sqrt{\sigma_D^2-\sigma_{MC}^2}$", "magma")
    fig.colorbar(m3, ax=axes[0, 2])
    m4 = _draw_map(axes[0, 3], X_EDGES, Y_EDGES, n_d.astype(float), xl, yl,
                   "N Data per cell", "Greys", fmt="{:.0f}")
    fig.colorbar(m4, ax=axes[0, 3])

    m5 = _draw_map(axes[1, 0], X_EDGES, Y_EDGES, mu_d, xl, yl,
                   r"$\langle p\rangle$ Data [GeV]", "plasma", mvmin, mvmax)
    fig.colorbar(m5, ax=axes[1, 0])
    m6 = _draw_map(axes[1, 1], X_EDGES, Y_EDGES, mu_m, xl, yl,
                   r"$\langle p\rangle$ MC [GeV]", "plasma", mvmin, mvmax)
    fig.colorbar(m6, ax=axes[1, 1])
    m7 = _draw_map(axes[1, 2], X_EDGES, Y_EDGES, dmu, xl, yl,
                   r"$\langle p\rangle_{D} - \langle p\rangle_{MC}$ [GeV]", "coolwarm")
    fig.colorbar(m7, ax=axes[1, 2])
    # relative to beam energy
    m8 = _draw_map(axes[1, 3], X_EDGES, Y_EDGES, mu_d - args.beam, xl, yl,
                   rf"$\langle p\rangle_D - E_{{beam}}$ ({args.beam:g}) [GeV]", "coolwarm")
    fig.colorbar(m8, ax=axes[1, 3])

    add_hps_label(axes[0, 0])
    fig.suptitle(f"Hit pattern {args.pattern}  [{lab}]  @ {args.beam:g} GeV", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    tag = lab.replace(' ', '').replace('/', '').replace(',', '_')
    out = f"{args.out_dir}/map_{tag}_{args.beam:g}GeV.pdf"
    fig.savefig(out); fig.savefig(out.replace(".pdf", ".png"), dpi=130)
    print("Saved:", out)

    # --- Per-cell Gaussian fit canvas (the usual diagnostic plots) ---
    nx, ny = len(X_EDGES) - 1, len(Y_EDGES) - 1
    # cells that have data present, ordered (phi row, tanLambda col)
    cell_keys = [(i, j) for i in range(nx) for j in range(ny) if (i, j) in cells_d]
    if cell_keys:
        n_cols = ny
        n_rows = (len(cell_keys) + n_cols - 1) // n_cols
        figf, faxes = plt.subplots(n_rows, n_cols,
                                   figsize=(3.8 * n_cols, 3.0 * n_rows),
                                   squeeze=False)
        figf.suptitle(f"Hit pattern {args.pattern} [{lab}] @ {args.beam:g} GeV  "
                      f"(per-cell momentum fits)", fontsize=11, y=1.002)
        for idx, (i, j) in enumerate(cell_keys):
            row, col = divmod(idx, n_cols)
            cd = cells_d[(i, j)]
            cm = cells_m.get((i, j))
            rel_d, rel_d_e = _rel_sigma(cd["fit"])
            rel_m, rel_m_e = _rel_sigma(cm["fit"]) if cm else (np.nan, np.nan)
            s2 = rel_d ** 2 - rel_m ** 2
            st = np.sqrt(s2) if np.isfinite(s2) and s2 > 0 else 0.0
            sigmast = (np.sqrt((rel_d * rel_d_e) ** 2 + (rel_m * rel_m_e) ** 2) / st
                       if st > 0 else 0.0)
            title = (rf"$\phi_0\in[{X_EDGES[i]:.2f},{X_EDGES[i+1]:.2f}]$" "\n"
                     rf"tan$\lambda\in[{Y_EDGES[j]:.3f},{Y_EDGES[j+1]:.3f}]$  "
                     rf"$N_D$={n_d[i, j]}")
            _draw_fit_on_ax(
                faxes[row][col], r"$p$ [GeV]",
                cd["centers"], cd["contents"], cd["errors"], cd["fit"], "Data", "black",
                (cm["centers"] if cm else cd["centers"]),
                (cm["contents"] if cm else np.zeros_like(cd["contents"])),
                (cm["errors"] if cm else np.zeros_like(cd["errors"])),
                (cm["fit"] if cm else None), "MC (beam)", "#3498db",
                "relative", st, sigmast, title=title, compact=True,
                curve_n_sigma=SIGMA_RANGE)
        for idx in range(len(cell_keys), n_rows * n_cols):
            row, col = divmod(idx, n_cols)
            faxes[row][col].set_visible(False)
        figf.tight_layout(rect=[0, 0, 1, 0.99])
        outf = f"{args.out_dir}/map_{tag}_{args.beam:g}GeV_fits.pdf"
        figf.savefig(outf, bbox_inches="tight")
        figf.savefig(outf.replace(".pdf", ".png"), dpi=110)
        print("Saved:", outf)


if __name__ == "__main__":
    main()
