"""Mass-window selection efficiency study for HPS signal MC.

For each signal MC mass point, applies the ABCD region selection and
z-signal cut, then measures what fraction of events fall within the
±N_sigma mass window used by the ABCD analysis.

Produces two plots:
  1. Efficiency vs signal mass (fixed window = sr_sigmas × σ(m)).
  2. Efficiency vs window size (sweeping sr_sigmas), with one curve per
     region showing the n_total-weighted average over all mass points
     and a shaded band spanning the per-mass-point range.

Usage
-----
    python -m hpsplot.analysis.mass_window_efficiency <config.yaml> [-v]
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import yaml

from ..utils import safe_evaluate, extract_branch_names
from ..region import Region
from ..config import SampleConfig, RegionConfig
from ..sample import Sample
from ..plotting.style import add_hps_label

logger = logging.getLogger("hpsplot.analysis.mass_window_efficiency")


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def _eval_sigma(expr, m_gev):
    """Evaluate mass-resolution polynomial sigma(m) at mass m [GeV]."""
    result = safe_evaluate(expr, {"m": np.array([m_gev])})
    return float(np.asarray(result).flat[0])


def _extract_mass_in_zsig(data, region_cfg, z_var, mass_var, z_min, z_max):
    """Return reconstructed mass array for events passing region + z-signal cuts.

    This is the expensive step (region mask + array slicing).  The result is
    cached and reused for every sigma value in the window scan.
    """
    region = Region(region_cfg)
    mask = region.apply(data)
    if not np.any(mask):
        return np.array([], dtype=float)

    z_arr    = np.asarray(safe_evaluate(z_var,    data, mask=mask), dtype=float)
    mass_arr = np.asarray(safe_evaluate(mass_var, data, mask=mask), dtype=float)
    z_mask   = (z_arr >= z_min) & (z_arr <= z_max)
    return mass_arr[z_mask]


def _eff_from_mass(mass_z, m_pole, sigma, sr_sigmas):
    """Compute window efficiency from a pre-filtered mass array.

    Returns (n_total, n_window, efficiency, efficiency_err).
    """
    n_total = len(mass_z)
    if n_total == 0:
        return 0, 0, 0.0, 0.0
    hw = sr_sigmas * sigma
    n_window = int(np.sum((mass_z >= m_pole - hw) & (mass_z <= m_pole + hw)))
    eff     = n_window / n_total
    eff_err = np.sqrt(eff * (1.0 - eff) / n_total)
    return n_total, n_window, eff, eff_err


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run(config_path):
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)

    outdir = Path(cfg.get("output_dir", "plots/mass_window_efficiency"))
    outdir.mkdir(parents=True, exist_ok=True)
    fmt = cfg.get("output_format", "pdf")

    tree_name    = cfg.get("tree", "preselection")
    mass_var     = cfg.get("mass_variable", "vertex_mass")
    z_var        = cfg.get("z_variable",   "min_y0")
    aliases      = cfg.get("aliases", {})
    z_min        = float(cfg.get("z_signal_min", 0.2))
    z_max        = float(cfg.get("z_signal_max", 1.0e9))
    sr_sigmas    = float(cfg.get("sr_sigmas", 1.5))
    signal_label = cfg.get("signal_label", "Signal")

    # Window scan range (default: 0.5 to 4.0 in 0.1 steps)
    sigma_scan = cfg.get(
        "sr_sigmas_scan",
        list(np.round(np.arange(0.5, 4.05, 0.1), 2)),
    )
    sigma_scan = np.array(sigma_scan, dtype=float)

    regions_cfg  = cfg.get("regions", {})
    samples_list = cfg.get("samples", [])

    all_branches = set()
    all_branches |= extract_branch_names(mass_var)
    all_branches |= extract_branch_names(z_var)
    for rinfo in regions_cfg.values():
        all_branches |= extract_branch_names(rinfo["selection"])

    # results[region_name]        = [(ap_mass, n_total, n_window, eff, eff_err)]
    # mass_cache[(rname, ap_mass)] = (sigma_at_mpole, mass_z_array)
    results    = {rname: [] for rname in regions_cfg}
    mass_cache = {}

    for sample_info in samples_list:
        sdir    = sample_info["directory"]
        ap_mass = float(sample_info["ap_mass"])
        sname   = sample_info.get("name", f"m{int(round(ap_mass * 1000))}MeV")

        logger.info("Loading %s (m = %.0f MeV)…", sname, ap_mass * 1000)

        sc     = SampleConfig(name=sname, directory=sdir,
                              sample_type="signal", tree=tree_name)
        sample = Sample(sc)
        data   = sample.load(all_branches, aliases=aliases)

        n_loaded = next(iter(data.values())).shape[0] if data else 0
        logger.info("  %d events loaded", n_loaded)

        for rname, rinfo in regions_cfg.items():
            res_expr = rinfo.get("mass_resolution")
            if not res_expr:
                logger.warning("No mass_resolution for region %s — skipping.", rname)
                continue
            sigma = _eval_sigma(res_expr, ap_mass)

            rc     = RegionConfig(name=rname, selection=rinfo["selection"])
            mass_z = _extract_mass_in_zsig(data, rc, z_var, mass_var, z_min, z_max)
            mass_cache[(rname, ap_mass)] = (sigma, mass_z)

            n_total, n_window, eff, eff_err = _eff_from_mass(mass_z, ap_mass, sigma, sr_sigmas)

            logger.info(
                "  %-6s  σ = %.4f GeV  hw = %.4f GeV"
                "  n_total = %5d  n_window = %5d  eff = %.4f ± %.4f",
                rname, sigma, sr_sigmas * sigma, n_total, n_window, eff, eff_err,
            )
            results[rname].append((ap_mass, n_total, n_window, eff, eff_err))

    _make_mass_plot(results, regions_cfg, sr_sigmas, signal_label, outdir, fmt)
    _make_window_scan_plot(mass_cache, regions_cfg, sigma_scan, sr_sigmas,
                           signal_label, outdir, fmt)
    _make_window_scan_per_mass_plot(mass_cache, regions_cfg, sigma_scan, sr_sigmas,
                                    signal_label, outdir, fmt)
    _write_text_summary(results, regions_cfg, sr_sigmas, z_min, outdir)


# ---------------------------------------------------------------------------
# Plot 1: efficiency vs signal mass (fixed window)
# ---------------------------------------------------------------------------

def _make_mass_plot(results, regions_cfg, sr_sigmas, signal_label, outdir, fmt):
    from scipy.special import erf
    exp_eff = float(erf(sr_sigmas / np.sqrt(2)))

    fig, ax = plt.subplots(figsize=(8, 5))

    for rname, rinfo in regions_cfg.items():
        pts = [p for p in results[rname] if p[2] > 0]
        if not pts:
            continue
        masses_mev = np.array([p[0] * 1000 for p in pts])
        effs       = np.array([p[3] for p in pts])
        errs       = np.array([p[4] for p in pts])
        ax.errorbar(masses_mev, effs, yerr=errs, fmt="o-",
                    label=rinfo.get("label", rname),
                    color=rinfo.get("color"),
                    capsize=3, linewidth=1.5, markersize=5)

    ax.axhline(exp_eff, color="gray", linestyle="--", linewidth=1.2,
               label=f"Gaussian expectation ({exp_eff:.1%})")

    ax.set_xlabel("Signal mass [MeV]", fontsize=12)
    ax.set_ylabel(f"Mass-window efficiency (half-width $= {sr_sigmas:.1f}\\sigma$)", fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    add_hps_label(ax, label="HPS", sublabel=signal_label)

    outpath = outdir / f"mass_window_efficiency.{fmt}"
    fig.savefig(outpath, bbox_inches="tight")
    logger.info("Mass-efficiency plot saved → %s", outpath)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plot 2: efficiency vs window size (sweep sr_sigmas)
# ---------------------------------------------------------------------------

def _make_window_scan_plot(mass_cache, regions_cfg, sigma_scan, nominal_sigma,
                            signal_label, outdir, fmt):
    from scipy.special import erf

    fig, ax = plt.subplots(figsize=(8, 5))

    for rname, rinfo in regions_cfg.items():
        # Collect (sigma_at_mpole, mass_z, ap_mass) for this region
        entries = [
            (sigma, mass_z, ap_mass)
            for (rn, ap_mass), (sigma, mass_z) in mass_cache.items()
            if rn == rname and len(mass_z) > 0
        ]
        entries.sort(key=lambda t: t[2])  # sort by mass for reproducibility
        if not entries:
            continue

        mean_effs = np.zeros(len(sigma_scan))
        min_effs  = np.ones(len(sigma_scan))
        max_effs  = np.zeros(len(sigma_scan))

        for i, sr_s in enumerate(sigma_scan):
            effs_i, weights_i = [], []
            for sigma, mass_z, ap_mass in entries:
                n_total, _, eff, _ = _eff_from_mass(mass_z, ap_mass, sigma, sr_s)
                if n_total > 0:
                    effs_i.append(eff)
                    weights_i.append(n_total)

            if effs_i:
                w = np.array(weights_i, dtype=float)
                e = np.array(effs_i,    dtype=float)
                mean_effs[i] = np.dot(w, e) / w.sum()
                min_effs[i]  = e.min()
                max_effs[i]  = e.max()
            else:
                mean_effs[i] = min_effs[i] = max_effs[i] = 0.0

        color = rinfo.get("color")
        label = rinfo.get("label", rname)
        ax.plot(sigma_scan, mean_effs, "-", label=label, color=color, linewidth=1.8)
        ax.fill_between(sigma_scan, min_effs, max_effs, alpha=0.15, color=color)

    # Gaussian reference
    xs = np.linspace(sigma_scan[0], sigma_scan[-1], 300)
    ax.plot(xs, erf(xs / np.sqrt(2)), "k--", linewidth=1.2, label="Gaussian")

    # Mark the nominal window
    ax.axvline(nominal_sigma, color="gray", linestyle=":", linewidth=1.2,
               label=f"Current: {nominal_sigma:.1f}σ")

    ax.set_xlabel("Window half-width [$n_\\sigma$]", fontsize=12)
    ax.set_ylabel("Mass-window efficiency", fontsize=12)
    ax.set_ylim(0, 1.15)
    ax.legend(loc="center right", fontsize=10)
    ax.grid(True, alpha=0.3)
    add_hps_label(ax, label="HPS", sublabel=signal_label)

    outpath = outdir / f"window_scan_efficiency.{fmt}"
    fig.savefig(outpath, bbox_inches="tight")
    logger.info("Window-scan plot saved → %s", outpath)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plot 3: efficiency vs window size, one subplot per mass point
# ---------------------------------------------------------------------------

def _make_window_scan_per_mass_plot(mass_cache, regions_cfg, sigma_scan,
                                     nominal_sigma, signal_label, outdir, fmt):
    from scipy.special import erf
    import math

    masses = sorted({ap_mass for (_, ap_mass) in mass_cache})
    n = len(masses)
    if n == 0:
        return

    ncols = min(n, 5)
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(3.2 * ncols, 2.8 * nrows),
                             sharex=True, sharey=True)
    axes_flat = np.array(axes).flatten()

    xs_gauss = np.linspace(sigma_scan[0], sigma_scan[-1], 300)
    gauss_ref = erf(xs_gauss / np.sqrt(2))

    legend_handles = []
    legend_labels  = []

    for idx, ap_mass in enumerate(masses):
        ax = axes_flat[idx]

        ax.plot(xs_gauss, gauss_ref, "k--", linewidth=0.9, zorder=0)
        ax.axvline(nominal_sigma, color="gray", linestyle=":", linewidth=0.9, zorder=0)

        for rname, rinfo in regions_cfg.items():
            key = (rname, ap_mass)
            if key not in mass_cache:
                continue
            sigma, mass_z = mass_cache[key]
            if len(mass_z) == 0:
                continue

            effs = np.array([
                _eff_from_mass(mass_z, ap_mass, sigma, sr_s)[2]
                for sr_s in sigma_scan
            ])
            color = rinfo.get("color")
            label = rinfo.get("label", rname)
            line, = ax.plot(sigma_scan, effs, "-", color=color,
                            linewidth=1.4, label=label)
            if idx == 0:
                legend_handles.append(line)
                legend_labels.append(label)

        ax.set_title(f"{int(round(ap_mass * 1000))} MeV", fontsize=9)
        ax.set_ylim(0, 1.15)
        ax.grid(True, alpha=0.25)
        ax.tick_params(labelsize=7)

    # Hide unused panels
    for idx in range(n, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    # Axis labels on outer edges only
    for ax in axes_flat[:n]:
        row = np.where(axes_flat == ax)[0][0] // ncols
        col = np.where(axes_flat == ax)[0][0] % ncols
        if row == nrows - 1 or (n - col) <= ncols - (nrows - 1) * ncols:
            ax.set_xlabel("Half-width [$n_\\sigma$]", fontsize=8)
        if col == 0:
            ax.set_ylabel("Efficiency", fontsize=8)

    # Gaussian + nominal in the legend
    legend_handles += [
        plt.Line2D([0], [0], color="k",    linestyle="--", linewidth=0.9),
        plt.Line2D([0], [0], color="gray", linestyle=":",  linewidth=0.9),
    ]
    legend_labels += ["Gaussian", f"{nominal_sigma:.1f}σ"]

    fig.legend(legend_handles, legend_labels,
               loc="lower right", bbox_to_anchor=(1.0, 0.0),
               fontsize=8, frameon=True, ncol=1)

    fig.suptitle(f"Mass-window efficiency vs. window size — {signal_label}",
                 fontsize=10, y=1.01)
    fig.tight_layout()

    outpath = outdir / f"window_scan_per_mass.{fmt}"
    fig.savefig(outpath, bbox_inches="tight")
    logger.info("Per-mass window-scan plot saved → %s", outpath)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Text summary
# ---------------------------------------------------------------------------

def _write_text_summary(results, regions_cfg, sr_sigmas, z_min, outdir):
    summary_path = outdir / "mass_window_efficiency.txt"
    header = (f"# Mass window efficiency  sr_sigmas={sr_sigmas}  z_signal_min={z_min}\n"
              f"# {'mass_GeV':>10}  {'region':>6}  {'sigma_GeV':>10}  "
              f"{'n_total':>8}  {'n_window':>9}  {'efficiency':>12}\n")
    lines = [header]
    for rname, rinfo in regions_cfg.items():
        for ap_mass, n_total, n_window, eff, eff_err in results[rname]:
            sigma = _eval_sigma(rinfo.get("mass_resolution", "0"), ap_mass)
            lines.append(
                f"  {ap_mass:>10.4f}  {rname:>6}  {sigma:>10.5f}  "
                f"{n_total:>8d}  {n_window:>9d}  {eff:>9.4f} ± {eff_err:.4f}\n"
            )
    with open(summary_path, "w") as fh:
        fh.writelines(lines)
    logger.info("Text summary → %s", summary_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    pkg_logger = logging.getLogger("hpsplot")
    pkg_logger.setLevel(logging.INFO)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="YAML config file")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    if args.verbose:
        pkg_logger.setLevel(logging.DEBUG)

    run(args.config)


if __name__ == "__main__":
    main()
