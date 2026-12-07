#!/usr/bin/env python
"""Kinematic distributions: 10% data vs SIMP signal, in the ABCD signal regions.

For a single SIMP mass point (default 120 MeV) this script:

  1. Loads the v11 10% dataset and the v11 SIMP MC once.
  2. For each of the 10 ABCD (hit-category, min|y0| band) signal regions,
     applies the *exact* ABCD selection (hit category, psum in [1.5,3.0],
     vtx_z>5, vtx_proj_sig<cut, min|y0| band) plus the mass window
     |m - m_reco| < 1.7 * sigma_cat(m_reco), where m_reco = (1.8/3.0)*m_A'
     is the reconstructed mass (the samples are labeled by the A' mass, but
     data/ABCD live in reconstructed mass; see RECO_OVER_AP).
  3. Overlays the data passing those cuts with the SIMP signal, normalized so
     that its integral in the region equals the expected yield from Majd's
     signal JSONs (data/majd), taken at the nearest grid mass (125 MeV) for a
     handful of benchmark epsilon values in [1e-4, 1e-3].

Signal SHAPE comes from the MC with per-event SIMP lifetime reweighting
(eps-dependent, via simp_scaling); signal NORMALIZATION comes from data/majd.
Majd yields are quoted at full-2021 luminosity and are brought onto the 10%
dataset with --signal-scale (default 0.111316 = 8.354/75 pb^-1).

The bin -> region mapping matches the ABCD convention:
    bin1 (bounded lower |y0| band)  <->  signal_regionlo
    bin2 (upper |y0| band, unbounded) <-> signal_regionhi

Usage:
    HPSPLOT_LOAD_BATCH_FILES=40 python scripts/kinematics_data_vs_signal.py -v
"""
import argparse
import json
import logging
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hpsplot.config import SampleConfig
from hpsplot.sample import Sample
from hpsplot.utils import safe_evaluate
from hpsplot import simp_scaling
from hpsplot.plotting.style import set_hps_style, add_hps_label

logger = logging.getLogger("kin_data_vs_sig")

# --------------------------------------------------------------------------
# Static configuration
# --------------------------------------------------------------------------
DATA_DIR = "/sdf/data/hps/physics2021/preselection/v11/data_10pc/"
SIG_BASE = "/sdf/data/hps/physics2021/preselection/v11/simp_signal_smeared"
MAJD_DIR = "data/majd"
MAJD_FILE = "results_is{cat}_MGFixedCut_epsgrid150_4pi.json"

# ABCD selection per hit category. proj = vtx_proj_sig cut; the two min|y0|
# bands: bin1 = (lo, hi) bounded, bin2 = (hi, inf).  Resolution polynomial
# sigma(m) with m in GeV, sigma in GeV (matches the v15_majd ABCD config).
CATS = {
    "L1L1": dict(proj=2.5, bin1=(0.24, 0.34), bin2=(0.34, None),
                 res=(0.0019717, -0.0114, 0.160)),
    "L1L2": dict(proj=2.8, bin1=(0.28, 0.48), bin2=(0.48, None),
                 res=(0.0023306, -0.0135, 0.158)),
    "L2L2": dict(proj=3.9, bin1=(0.46, 0.66), bin2=(0.66, None),
                 res=(0.0020161, -0.0068, 0.118)),
    "L2L3": dict(proj=3.2, bin1=(0.44, 0.74), bin2=(0.74, None),
                 res=(0.0017843, 0.0066, 0.0634)),
    "L3L3": dict(proj=4.1, bin1=(0.42, 0.82), bin2=(0.82, None),
                 res=(0.0018592, 0.0153, 0.0815)),
}
BIN_TO_REGION = {"bin1": "signal_regionlo", "bin2": "signal_regionhi"}

# Aliases (from the ABCD config + vanilla config.yaml) mapping friendly names
# to full ROOT branch paths.
ALIASES = {
    "vertex_mass": "vertex./vertex.invM_",
    "vertex_z":    "vertex./vertex.pos_.fZ",
    "vtx_chi2":    "vertex./vertex.chi2_",
    "vtx_x":       "vertex./vertex.pos_.fX",
    "vtx_y":       "vertex./vertex.pos_.fY",
    "ele_px": "ele./ele.px_", "ele_py": "ele./ele.py_", "ele_pz": "ele./ele.pz_",
    "pos_px": "pos./pos.px_", "pos_py": "pos./pos.py_", "pos_pz": "pos./pos.pz_",
    "ele_d0": "ele./ele.track_/ele.track_.d0_",
    "pos_d0": "pos./pos.track_/pos.track_.d0_",
    "ele_z0": "ele./ele.track_/ele.track_.z0_",
    "pos_z0": "pos./pos.track_/pos.track_.z0_",
    "ele_clus_energy": "ele./ele.cluster_/ele.cluster_.energy_",
    "pos_clus_energy": "pos./pos.cluster_/pos.cluster_.energy_",
    "ele_clus_time": "ele./ele.cluster_/ele.cluster_.time_",
    "pos_clus_time": "pos./pos.cluster_/pos.cluster_.time_",
    # truth branches for SIMP lifetime reweighting
    "true_vd_z": "true_vd./true_vd.vtx_z_",
}

# Kinematic variables to draw: (name, expression, bins, xmin, xmax, xlabel)
VARIABLES = [
    ("vertex_mass",     "vertex_mass",                          40, None, None, r"$m_{e^+e^-}$ [GeV]"),
    ("vtx_z",           "vertex_z",                             40, -20.0, 100.0, r"$z_{vtx}$ [mm]"),
    ("min_y0",          "min_y0",                               40, 0.0, 1.2, r"min $|y_0|$ [mm]"),
    ("vtx_proj_sig",    "vtx_proj_sig",                         40, 0.0, 6.0, "Vertex projection significance"),
    ("psum",            "psum",                                 40, 1.4, 3.1, r"$p_{e^-}+p_{e^+}$ [GeV]"),
    ("ele_p",           "sqrt(ele_px**2+ele_py**2+ele_pz**2)",  40, 0.0, 2.5, r"$p^{e^-}$ [GeV]"),
    ("pos_p",           "sqrt(pos_px**2+pos_py**2+pos_pz**2)",  40, 0.0, 2.5, r"$p^{e^+}$ [GeV]"),
    ("ele_pz",          "ele_pz",                               40, 0.0, 2.5, r"$p_z^{e^-}$ [GeV]"),
    ("pos_pz",          "pos_pz",                               40, 0.0, 2.5, r"$p_z^{e^+}$ [GeV]"),
    ("vtx_chi2",        "vtx_chi2",                             40, 0.0, 20.0, r"$\chi^2_{vtx}$"),
    ("ele_clus_energy", "ele_clus_energy",                      40, 0.0, 2.5, r"$E_{clus}^{e^-}$ [GeV]"),
    ("pos_clus_energy", "pos_clus_energy",                      40, 0.0, 2.5, r"$E_{clus}^{e^+}$ [GeV]"),
    ("d0_sum",          "ele_d0 + pos_d0",                      40, -4.0, 4.0, r"$d_0^{e^-}+d_0^{e^+}$ [mm]"),
    ("clus_dt",         "ele_clus_time - pos_clus_time",        40, -10.0, 10.0, r"$\Delta t_{clus}$ [ns]"),
]

# Branches referenced by selections / weights that are not pulled in by the
# variable expressions.
BASE_BRANCHES = {
    "isL1L1", "isL1L2", "isL2L2", "isL2L3", "isL3L3",
    "psum", "min_y0", "vtx_proj_sig", "vertex_mass", "vertex_z",
}
SIG_EXTRA_BRANCHES = {"true_vd_z", "true_vd_betagamma", "weight"}

SIG_COLORS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]

# SIMP dark-sector parameters (from config_simp_eps2_scan_120.yaml)
SIMP = dict(alpha_d=0.01, vd_mass_ratio=0.6, pid_mass_ratio=0.3333)
GEN_LENGTH_MM = 1500.0
TARGET_Z_MM = -1.1

# The SIMP signal samples are labeled/stored by the dark-photon mass m_A' (the
# ntuple vertex_mass peaks at the sample label, e.g. simp120MeV -> ~120 MeV).
# The physical reconstructed e+e- mass is m_reco = (1.8/3.0)*m_A' = vd_mass_ratio
# * m_A'.  Data (and the ABCD estimate) live in reconstructed mass, so before
# overlaying we translate the signal onto the reco-mass axis (scale vertex_mass
# by this factor) and center the data mass window at the reco mass.
RECO_OVER_AP = 1.8 / 3.0


def sigma_cat(cat, m_gev):
    p0, p1, p2 = CATS[cat]["res"]
    return p0 + p1 * m_gev + p2 * m_gev ** 2


def all_branches_needed():
    br = set(BASE_BRANCHES)
    for _, expr, *_ in VARIABLES:
        from hpsplot.utils import extract_branch_names
        br |= extract_branch_names(expr)
    return br


def make_sample_cfg(name, directory, stype):
    return SampleConfig(name=name, directory=directory, sample_type=stype,
                        tree="preselection",
                        aliases=dict(ALIASES), exclude_runs=[], weight_scan=[])


def load_data(branches):
    cfg = make_sample_cfg("data", DATA_DIR, "data")
    logger.info("Loading DATA from %s", DATA_DIR)
    return Sample(cfg).load(branches, aliases=ALIASES)


def load_signal(branches, mass_mev):
    sig_dir = f"{SIG_BASE}/simp{mass_mev}MeV"
    cfg = make_sample_cfg("signal", sig_dir, "signal")
    logger.info("Loading SIGNAL from %s", sig_dir)
    return Sample(cfg).load(branches, aliases=ALIASES)


def majd_yield(cat, region_key, eps, mass_mev_grid=125.0):
    """Expected signal yield (full-2021 lumi) from Majd's JSON, nearest grid mass."""
    d = json.load(open(Path(MAJD_DIR) / MAJD_FILE.format(cat=cat)))
    best = None
    for pt in d["data"]:
        if abs(pt["mass_MeV"] - mass_mev_grid) < 1e-6:
            if best is None or abs(pt["epsilon"] - eps) < abs(best["epsilon"] - eps):
                best = pt
    if best is None:
        return 0.0
    return float(best[region_key])


def majd_mass_grid():
    """Mass grid (MeV) on which Majd's yields are tabulated."""
    d = json.load(open(Path(MAJD_DIR) / MAJD_FILE.format(cat="L1L1")))
    return [float(m) for m in d["metadata"]["mass_grid_MeV"]]


def nearest_majd_mass(mass_mev):
    """Snap a sample mass (MeV) to the nearest Majd grid point (no interpolation)."""
    grid = majd_mass_grid()
    return min(grid, key=lambda g: abs(g - mass_mev))


def discover_masses(min_mev, max_mev):
    """Available SIMP sample masses (MeV) on disk within [min_mev, max_mev]."""
    masses = []
    for p in sorted(Path(SIG_BASE).glob("simp*MeV")):
        m = re.match(r"simp(\d+)MeV$", p.name)
        if m:
            mev = int(m.group(1))
            if min_mev <= mev <= max_mev:
                masses.append(mev)
    return sorted(masses)


def build_cache(dataset, mass_scale=1.0):
    """Precompute all mass-INDEPENDENT quantities over a full dataset once.

    The only per-mass part of a region is the mass window; everything else
    (variable arrays, hit category, psum/proj/vtx_z/min|y0| cuts) is identical
    across masses. Evaluating these once and reusing them turns the per-mass
    cost from ~140 full-array expression evals into a few cheap boolean ANDs.

    ``mass_scale`` rescales the reconstructed-mass axis: 1.0 for data (already
    reco), RECO_OVER_AP for signal (stored at m_A', translated to m_reco).  Only
    ``vertex_mass`` is scaled; the base region cuts do not depend on it.

    Returns {"vars": {vname: array}, "mass": array, "base": {(cat,bin): mask}}.
    """
    varvals = {}
    for vname, vexpr, *_ in VARIABLES:
        try:
            arr = np.asarray(safe_evaluate(vexpr, dataset), dtype=float)
            if vname == "vertex_mass":
                arr = arr * mass_scale
            varvals[vname] = arr
        except Exception as e:  # pragma: no cover
            logger.warning("cache eval %s failed: %s", vname, e)
            varvals[vname] = None
    mass = np.asarray(safe_evaluate("vertex_mass", dataset), dtype=float) * mass_scale
    psum = np.asarray(dataset["psum"], dtype=float)
    vps = np.asarray(dataset["vtx_proj_sig"], dtype=float)
    vz = np.asarray(safe_evaluate("vertex_z", dataset), dtype=float)
    y0 = np.asarray(dataset["min_y0"], dtype=float)
    base = {}
    for cat, c in CATS.items():
        core = (np.asarray(dataset[f"is{cat}"], dtype=bool)
                & (psum > 1.5) & (psum < 3.0) & (vps < c["proj"]) & (vz > 5.0))
        for binname in ("bin1", "bin2"):
            lo, hi = c[binname]
            m2 = core & (y0 > lo)           # new array; does not mutate `core`
            if hi is not None:
                m2 = m2 & (y0 < hi)
            base[(cat, binname)] = m2
    return {"vars": varvals, "mass": mass, "base": base}


def masked_region(cache, cat, binname, mass_point_gev):
    """Apply the per-mass mass window on top of the cached base region mask."""
    hw = 1.7 * sigma_cat(cat, mass_point_gev)
    m = cache["mass"]
    dmask = cache["base"][(cat, binname)] & (np.abs(m - mass_point_gev) < hw)
    return dmask, hw


def signal_weights_per_eps(sig_data, mass_point_gev, eps_list):
    """Return {eps: per-event weight array} via SIMP lifetime reweighting."""
    ap_mass_mev = mass_point_gev * 1000.0
    m_pi_D, m_V_D, f_pi_D = simp_scaling.dark_masses(
        ap_mass_mev, SIMP["vd_mass_ratio"], SIMP["pid_mass_ratio"])
    rho_frac, phi_frac = simp_scaling.dark_branching_fractions(
        SIMP["alpha_d"], m_pi_D, m_V_D, f_pi_D, ap_mass_mev)
    logger.info("SIMP m=%.0f MeV: rho_frac=%.4f phi_frac=%.4f",
                ap_mass_mev, rho_frac, phi_frac)
    z_vd = np.asarray(safe_evaluate("true_vd_z", sig_data), dtype=float)
    bg = np.asarray(sig_data["true_vd_betagamma"], dtype=float)
    bw = np.asarray(sig_data["weight"], dtype=float)
    out = {}
    for eps in eps_list:
        eps2 = eps ** 2
        ctau_rho, ctau_phi = simp_scaling.dark_vector_ctau(
            SIMP["alpha_d"], m_pi_D, m_V_D, f_pi_D, ap_mass_mev, eps2)
        out[eps] = simp_scaling.simp_event_weights(
            z_vd, bg, bw, GEN_LENGTH_MM, ctau_rho, ctau_phi,
            rho_frac, phi_frac, TARGET_Z_MM)
    return out


def draw_region(cat, binname, data_cache, sig_cache, sig_w, eps_list,
                reco_mass_gev, ap_mass_mev, grid_mass_mev, sig_scale,
                outdir, out_format):
    region_key = BIN_TO_REGION[binname]
    # Window is centered on the reconstructed mass (both caches are on the reco
    # axis: data natively, signal via mass_scale=RECO_OVER_AP in build_cache).
    dmask, hw = masked_region(data_cache, cat, binname, reco_mass_gev)
    smask, _ = masked_region(sig_cache, cat, binname, reco_mass_gev)
    n_data = int(dmask.sum())

    # Per-eps majd yield (on 10% dataset scale) and the MC renormalization.
    yields = {eps: majd_yield(cat, region_key, eps, grid_mass_mev) * sig_scale
              for eps in eps_list}
    # Total signal weight over the FULL selected region (not per-panel/in-frame),
    # so every panel's curve integrates to the majd yield over the region.
    sig_tot = {eps: float(sig_w[eps][smask].sum()) for eps in eps_list}

    ncol = 4
    nrow = int(np.ceil(len(VARIABLES) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow))
    axes = np.atleast_1d(axes).ravel()

    for ax, (vname, vexpr, nb, xlo, xhi, xlab) in zip(axes, VARIABLES):
        dfull, sfull = data_cache["vars"].get(vname), sig_cache["vars"].get(vname)
        if dfull is None or sfull is None:
            ax.set_title(f"{vname}: eval error"); continue
        dvals = dfull[dmask]
        svals = sfull[smask]

        if vname == "vertex_mass":
            xlo = reco_mass_gev - 1.6 * hw
            xhi = reco_mass_gev + 1.6 * hw
        if xlo is None:
            finite = dvals[np.isfinite(dvals)]
            xlo, xhi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
        edges = np.linspace(xlo, xhi, nb + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])

        # Data: points with Poisson errors
        hd, _ = np.histogram(dvals, bins=edges)
        derr = np.sqrt(hd)
        ax.errorbar(centers, hd, yerr=derr, fmt="o", ms=3, color="black",
                    label=f"Data ({n_data})", zorder=5)

        # Signal per eps: reweighted shape, renormalized so the integral over
        # the full selected region equals the majd yield (sig_tot, not hs.sum()).
        for ci, eps in enumerate(eps_list):
            w = sig_w[eps][smask]
            hs, _ = np.histogram(svals, bins=edges, weights=w)
            tot = sig_tot[eps]
            if tot > 0 and yields[eps] > 0:
                hs = hs * (yields[eps] / tot)
            ax.step(centers, hs, where="mid", lw=1.4,
                    color=SIG_COLORS[ci % len(SIG_COLORS)],
                    label=fr"$\varepsilon$={eps:.0e} ({yields[eps]:.2g})")

        ax.set_xlabel(xlab, fontsize=9)
        ax.set_yscale("log")
        ax.tick_params(labelsize=8)
        ax.set_ylim(bottom=0.3)

    for ax in axes[len(VARIABLES):]:
        ax.axis("off")

    # Legend + title on the last used axis area
    handles, labels = axes[0].get_legend_handles_labels()
    lo, hi = CATS[cat][binname]
    band = f"{lo}<|y0|" + (f"<{hi}" if hi is not None else "")
    fig.legend(handles, labels, loc="lower right", fontsize=9, ncol=2,
               bbox_to_anchor=(0.99, 0.01), frameon=True)
    fig.suptitle(
        f"SIMP $m_{{A'}}$={ap_mass_mev} MeV "
        f"($m_{{reco}}$={reco_mass_gev*1000:.0f} MeV) vs 10% data — "
        f"{cat} {binname} ({band}),  "
        f"|m-{reco_mass_gev:.3f}|<1.7$\\sigma$ ($\\pm${hw*1000:.1f} MeV)\n"
        f"signal norm = Majd yield @{grid_mass_mev:.0f} MeV $\\times${sig_scale:g} "
        f"(shape = eps-reweighted MC, m_reco = 1.8/3.0 $m_{{A'}}$)",
        fontsize=11)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    out = Path(outdir) / f"kinematics_simp{ap_mass_mev}_{cat}_{binname}.{out_format}"
    fig.savefig(out)
    plt.close(fig)
    logger.info("  wrote %s  (n_data=%d, yields=%s)",
                out.name, n_data, {f"{e:.0e}": round(yields[e], 3) for e in eps_list})
    return dict(cat=cat, bin=binname, n_data=n_data,
                yields={f"{e:.1e}": yields[e] for e in eps_list})


def process_mass(mass_mev, data_cache, branches, eps_list, sig_scale, outdir, out_format):
    """Load one SIMP mass sample and draw all 10 region figures for it.

    `data_cache` (mass-independent) is built once by the caller and reused for
    every mass; only the small signal sample is (re)loaded and cached here.
    """
    mass_gev = mass_mev / 1000.0                 # m_A' (sample label)
    reco_gev = RECO_OVER_AP * mass_gev           # reconstructed mass (window center)
    grid_mass = nearest_majd_mass(mass_mev)
    logger.info("=== m_A'=%d MeV  (m_reco=%.1f MeV, majd grid mass=%.0f MeV) ===",
                mass_mev, reco_gev * 1000.0, grid_mass)

    sig_data = load_signal(branches | SIG_EXTRA_BRANCHES, mass_mev)
    # SIMP lifetime reweighting is driven by the true A' mass, so pass m_A'.
    sig_w = signal_weights_per_eps(sig_data, mass_gev, eps_list)
    # Translate the signal onto the reconstructed-mass axis (m_reco = 0.6 m_A').
    sig_cache = build_cache(sig_data, mass_scale=RECO_OVER_AP)

    summary = []
    for cat in CATS:
        for binname in ("bin1", "bin2"):
            summary.append(draw_region(cat, binname, data_cache, sig_cache, sig_w,
                                       eps_list, reco_gev, mass_mev, grid_mass,
                                       sig_scale, outdir, out_format))

    with open(outdir / f"summary_simp{mass_mev}.json", "w") as f:
        json.dump(dict(mass_MeV=mass_mev, reco_mass_MeV=round(reco_gev * 1000.0, 2),
                       grid_mass_MeV=grid_mass,
                       epsilons=eps_list, signal_scale=sig_scale,
                       regions=summary), f, indent=2)
    logger.info("  mass=%d MeV done: %d region figures", mass_mev, len(summary))
    return len(summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masses", default="auto",
                    help="comma-separated SIMP masses in MeV, or 'auto' for all "
                         "available samples in [60, 250] MeV")
    ap.add_argument("--mass", type=int, default=None,
                    help="single SIMP mass in MeV (shorthand; ignored if --masses set)")
    ap.add_argument("--epsilons", default="1e-4,2e-4,4e-4,6e-4,8e-4,1e-3",
                    help="comma-separated benchmark epsilon values (<=6)")
    ap.add_argument("--signal-scale", type=float, default=0.111316,
                    help="Majd (full-2021) yield -> 10%% dataset factor")
    ap.add_argument("--outdir", default="plots/kinematics_data_vs_simp")
    ap.add_argument("--format", default="pdf")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    set_hps_style()

    if args.masses != "auto":
        masses = [int(x) for x in args.masses.split(",") if x.strip()]
    elif args.mass is not None:
        masses = [args.mass]
    else:
        masses = discover_masses(60, 250)

    eps_list = [float(x) for x in args.epsilons.split(",") if x.strip()][:6]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    logger.info("masses=%s  eps=%s  signal_scale=%g  outdir=%s",
                masses, eps_list, args.signal_scale, outdir)

    branches = all_branches_needed()
    data = load_data(branches)   # expensive: loaded ONCE, reused for every mass
    logger.info("Building data cache (variables + base region masks) once...")
    data_cache = build_cache(data)
    del data                     # free the raw arrays; only the cache is needed now

    total = 0
    for mass_mev in masses:
        total += process_mass(mass_mev, data_cache, branches, eps_list,
                              args.signal_scale, outdir, args.format)

    logger.info("DONE. %d mass point(s), %d region figures total in %s",
                len(masses), total, outdir)


if __name__ == "__main__":
    main()
