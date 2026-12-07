"""Expected signal rate calculation for A' displaced-vertex searches.

Ports the physics from makeExpSigE3pt7.py to the 2021 hpsplot data format:
  - Loads truth MC (pretrigger vtx_z) to build the efficiency denominator.
  - Loads preselection signal MC (with mass window + z-cut) for the numerator.
  - Loads background MC (tritrig, wab) to compute dN/dm.
  - For each (mass, log10(eps2)) point computes:
        effVtx = sum_z { exp(-z/gcTau)/gcTau * Seff * eff(z) * dz }
        Nsig   = pi * 205.5 * eps2 * mass_MeV * radFrac * dNdm * effVtx
  - Finds the two-sided exclusion contour (Nsig = exc_threshold).
  - Writes results to JSON + matplotlib figures + contour text file.

Usage
-----
    python -m hpsplot.analysis.expected_signal_rate <config.yaml> [-v]
"""

import argparse
import glob
import json
import logging
import math
import re
from pathlib import Path

import numpy as np
import uproot
import yaml

logger = logging.getLogger("hpsplot.analysis.expected_signal_rate")


# ---------------------------------------------------------------------------
# Physics
# ---------------------------------------------------------------------------

def _calc_lifetime(mass_mev, eps2):
    """A' decay length * gamma [mm].

    From makeExpSigE3pt7.py:  8*(3.7/10)*(1e-8/eps2)*(100/mass)^2
    The 3.7 encodes the Summer-2020 beam energy. For 2021 (4.55 GeV) pass
    a different prefactor via config if needed.
    """
    return 8.0 * (3.7 / 10.0) * (1e-8 / eps2) * (100.0 / mass_mev) ** 2


def _eval_poly_str(expr, x):
    """Evaluate a polynomial expression string with variable x (alias m)."""
    return float(eval(  # noqa: S307 — controlled config input
        expr,
        {"__builtins__": {}, "math": math, "sqrt": math.sqrt,
         "exp": math.exp, "log": math.log, "pow": pow,
         "x": x, "m": x},
    ))


# ---------------------------------------------------------------------------
# Histogram / efficiency helpers
# ---------------------------------------------------------------------------

def _make_z_bins(n_bins, lo, hi):
    edges   = np.linspace(lo, hi, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return edges, centers


def _efficiency_hist(truth_z, sel_no_z, sel_with_z, z_edges):
    """Per-bin efficiency arrays (n_sel / n_truth).

    Returns (eff_no_z, eff_z, n_truth, n_no_z, n_z), all shape (n_bins,).
    """
    n_truth, _ = np.histogram(truth_z,   bins=z_edges)
    n_no_z,  _ = np.histogram(sel_no_z,  bins=z_edges)
    n_z,     _ = np.histogram(sel_with_z, bins=z_edges)

    with np.errstate(divide="ignore", invalid="ignore"):
        eff_no_z = np.where(n_truth > 0, n_no_z.astype(float) / n_truth, 0.0)
        eff_z    = np.where(n_truth > 0, n_z.astype(float)    / n_truth, 0.0)

    return eff_no_z, eff_z, n_truth, n_no_z, n_z


def _calc_seff(eff_no_z, n_truth, z_centers, z_lo=0.5, z_hi=2.5):
    """Seff = 1 / (avg of eff + binomial_err_up) in z window [z_lo, z_hi] mm.

    Mirrors the reference script which uses TEfficiency bins 51-53 (~0-3 mm)
    and adds GetEfficiencyErrorUp to get a conservative (upper-bound) estimate
    of the peak efficiency, then inverts it.
    """
    mask = (z_centers >= z_lo) & (z_centers <= z_hi)
    eff  = eff_no_z[mask]
    n    = n_truth[mask]
    # Binomial error up (Jeffreys interval approximation for small counts)
    err_up = np.where(n > 0, np.sqrt(eff * (1.0 - eff) / np.maximum(n, 1)), 0.0)
    avg = np.mean(eff + err_up)
    return (1.0 / avg) if avg > 0 else 1.0


def _integrate_effvtx(eff_z, seff, z_centers, gcTau, z_min=2.0):
    """effVtx = sum_z { exp(-z/gcTau)/gcTau * Seff * eff(z) * dz }."""
    dz   = z_centers[1] - z_centers[0] if len(z_centers) > 1 else 1.0
    mask = z_centers >= z_min
    zz   = z_centers[mask]
    eff  = eff_z[mask]
    with np.errstate(over="ignore", invalid="ignore"):
        w = np.exp(-zz / gcTau) / gcTau
    w = np.where(np.isfinite(w), w, 0.0)
    return float(np.sum(w * seff * eff * dz))


# ---------------------------------------------------------------------------
# File I/O helpers
# ---------------------------------------------------------------------------

def _extract_selection_branches(selection_expr):
    """Return branch names referenced in a boolean selection expression."""
    _skip = {"and", "or", "not", "True", "False", "None",
             "fabs", "abs", "sqrt", "log", "exp", "pow", "int", "float"}
    tokens = re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]*\b', selection_expr)
    return list(dict.fromkeys(t for t in tokens if t not in _skip))


def _eval_selection(arrays, selection_expr):
    """Evaluate a boolean selection expression against a dict of numpy arrays."""
    ns = {**arrays,
          "fabs": np.abs, "abs": np.abs,
          "sqrt": np.sqrt, "log": np.log, "exp": np.exp,
          "__builtins__": {}}
    return np.asarray(eval(selection_expr, ns), dtype=bool)  # noqa: S307


def _load_arrays(dir_pattern, tree_name, simple_branches, aliases=None,
                 selection=None):
    """Load branches from all ROOT files matching dir_pattern.

    Uses hpsplot's SampleConfig + Sample.load() so alias handling (split paths,
    TVector3 components) is identical to the rest of the framework.

    Parameters
    ----------
    dir_pattern : str
        Glob pattern for ROOT files (e.g. "/path/to/*.root").
    tree_name : str
        TTree name inside each file.
    simple_branches : list of str
        Branch / alias names to load.
    aliases : dict, optional
        Mapping of alias_name → full_branch_path, same format as config aliases.
    selection : str, optional
        Boolean expression applied after loading (e.g. "isL1L1 & psum > 3.0").
        Branch names are auto-extracted and loaded alongside simple_branches.

    Returns
    -------
    dict  {branch_name: np.ndarray}
    """
    from ..config import SampleConfig
    from ..sample import Sample

    if not glob.glob(dir_pattern):
        raise FileNotFoundError(f"No ROOT files matching: {dir_pattern}")

    all_branches = set(simple_branches)
    if selection:
        all_branches |= set(_extract_selection_branches(selection))

    sc     = SampleConfig(name="_tmp", directory=dir_pattern,
                          sample_type="signal", tree=tree_name)
    sample = Sample(sc)
    arrays = sample.load(all_branches, aliases=aliases or {})

    if selection:
        mask = _eval_selection(arrays, selection)
        n_before = len(next(iter(arrays.values())))
        arrays = {k: v[mask] for k, v in arrays.items()}
        logger.debug("  Selection '%s': %d / %d events pass",
                     selection, int(mask.sum()), n_before)

    return arrays


# ---------------------------------------------------------------------------
# Background dN/dm
# ---------------------------------------------------------------------------

def _read_summary_json(dir_pattern):
    """Read cross_section and n_events from a summary.json near dir_pattern."""
    import glob as _glob
    from pathlib import Path as _Path

    p = _Path(dir_pattern)
    candidates = [
        p.parent / "summary.json",
        _Path(str(p).split("*")[0]).parent / "summary.json",
    ]
    for cand in candidates:
        if cand.exists():
            with open(cand) as fh:
                raw = json.load(fh)
            if "summary" in raw and isinstance(raw["summary"], dict):
                raw = raw["summary"]
            xsec = float(raw["cross_section"])
            n_ev = int(raw["total_input_files"]) * int(raw["n_events_per_file"])
            return xsec, n_ev
    raise FileNotFoundError(f"summary.json not found near {dir_pattern}")


def _compute_dndm(bkg_list, mass_points_mev, mass_bin_mev, luminosity_pb,
                  default_tree, default_mass_var, aliases=None, selection=None):
    """Return dN/dm [events/MeV] for each mass point, summed over all backgrounds.

    Each background entry (dict) must have:
      dir_pattern  : glob pattern for ROOT files
    Optional (MC path — mutually exclusive with lumi_file):
      xsec_pb      : cross-section in pb (if omitted, read from summary.json)
      n_events     : total MC events generated (if omitted, read from summary.json)
    Optional (data path):
      lumi_file    : run-by-run lumi text file; triggers data-driven scaling.
                     The actual luminosity of the data files is computed
                     dynamically; counts are then scaled by target_lumi/data_lumi.
    Optional (both paths):
      tree         : tree name (falls back to default_tree)
      mass_variable: branch name / alias (falls back to default_mass_var)
      mass_unit    : 'GeV' (default) or 'MeV'
    """
    from ..sample import compute_luminosity

    dndm = np.zeros(len(mass_points_mev))

    for bkg in bkg_list:
        pattern   = bkg["dir_pattern"]
        tree_name = bkg.get("tree", default_tree)
        mass_var  = bkg.get("mass_variable", default_mass_var)
        unit      = bkg.get("mass_unit", "GeV")
        name      = bkg.get("name", pattern)

        logger.info("  Loading background '%s' …", name)

        # ---- determine scale factor ----------------------------------------
        if "lumi_file" in bkg:
            # Data-driven: count events in data, scale by target/data lumi
            data_lumi_pb = compute_luminosity(
                [pattern], bkg["lumi_file"],
            )
            if data_lumi_pb <= 0:
                logger.error("  Data lumi is zero for '%s' — skipping.", name)
                continue
            scale = luminosity_pb / data_lumi_pb
            logger.info(
                "  Data lumi=%.4f pb^-1  target=%.1f pb^-1  scale=%.3f",
                data_lumi_pb, luminosity_pb, scale,
            )
        else:
            # MC: scale by xsec * target_lumi / n_events
            if "xsec_pb" in bkg and "n_events" in bkg:
                xsec_pb  = float(bkg["xsec_pb"])
                n_events = float(bkg["n_events"])
            else:
                xsec_pb, n_events = _read_summary_json(pattern)
            scale = xsec_pb * luminosity_pb / n_events
            logger.info("  MC xsec=%.4g pb  n_events=%.3g  scale=%.4g",
                        xsec_pb, n_events, scale)

        # ---- load mass array -----------------------------------------------
        try:
            data_bkg = _load_arrays(pattern, tree_name, [mass_var], aliases=aliases,
                                    selection=selection)
        except FileNotFoundError as exc:
            logger.error("  Files not found: %s", exc)
            continue

        all_mass_mev = data_bkg[mass_var]
        if unit.upper() == "GEV":
            all_mass_mev = all_mass_mev * 1000.0

        half = mass_bin_mev / 2.0
        for i, m in enumerate(mass_points_mev):
            n_win = int(np.sum((all_mass_mev >= m - half) & (all_mass_mev < m + half)))
            dndm[i] += scale * n_win / mass_bin_mev
            logger.debug(
                "    mass=%d MeV: n_in_window=%d  Δ(dN/dm)=%.4g",
                m, n_win, scale * n_win / mass_bin_mev,
            )

    return dndm


# ---------------------------------------------------------------------------
# Per-mass computation
# ---------------------------------------------------------------------------

def _get_zcut(cfg, mass_mev):
    """Return the z-cut [mm] for a given mass using the config expressions."""
    mass_gev = mass_mev / 1000.0
    if "z_cut_fixed" in cfg:
        fixed = cfg["z_cut_fixed"]
        return float(fixed.get(mass_mev, fixed.get(str(mass_mev), 0.0)))
    lumi_nb = cfg["luminosity_pb"] * 1000.0
    vres    = _eval_poly_str(cfg["vtx_res_expr"], mass_gev) if "vtx_res_expr" in cfg else 0.0
    if "z_cut_expr" in cfg:
        return float(eval(  # noqa: S307
            cfg["z_cut_expr"],
            {"__builtins__": {}, "math": math, "log": math.log,
             "lumi_nb": lumi_nb, "vtx_res": vres,
             "m": mass_gev, "x": mass_gev},
        ))
    return 0.5 * math.log(lumi_nb) + 7.4 * vres


def _process_mass(mass_mev, dndm, cfg, z_edges, z_centers, aliases=None):
    """Full computation for one mass point.

    Returns a dict with efficiency arrays and eps2-scan results, or None on failure.
    """
    mass_gev = mass_mev / 1000.0

    # ---- z-cut -----------------------------------------------------------
    zcut = _get_zcut(cfg, mass_mev)

    # ---- mass window -----------------------------------------------------
    hw_sigmas = float(cfg.get("mass_window_hw_sigmas", 1.4))
    mres      = _eval_poly_str(cfg["mass_res_expr"], mass_mev)
    mass_hw   = hw_sigmas * mres  # MeV

    logger.info(
        "  mass=%d MeV  zCut=%.3f mm  mass_hw=%.2f MeV  dN/dm=%.4g",
        mass_mev, zcut, mass_hw, dndm,
    )

    # ---- truth MC (denominator) ------------------------------------------
    truth_pattern = cfg["truth_dir_pattern"].format(mass=mass_mev)
    truth_tree    = cfg.get("truth_tree", "tree")
    truth_z_var   = cfg.get("truth_z_variable", "vtx_z")
    truth_z_max   = float(cfg.get("truth_z_max_mm", 138.0))

    try:
        truth_data = _load_arrays(
            truth_pattern, truth_tree, [truth_z_var],
            aliases=aliases,
        )
        truth_z = truth_data[truth_z_var]
        truth_z = truth_z[truth_z <= truth_z_max]
    except FileNotFoundError as exc:
        logger.error("  Truth MC not found: %s", exc)
        return None

    # ---- signal MC (numerator) -------------------------------------------
    sig_pattern   = cfg["signal_dir_pattern"].format(mass=mass_mev)
    sig_tree      = cfg.get("signal_tree", "preselection")
    sig_mass_var  = cfg["signal_mass_variable"]
    sig_true_z    = cfg["signal_true_z_variable"]
    sig_zcut_var  = cfg.get("signal_z_cut_variable", sig_true_z)
    sig_mass_unit = cfg.get("signal_mass_unit", "GeV")

    # selection     : applied to ALL signal MC (affects both eff_no_z and eff_z)
    # signal_selection : applied ONLY when building eff_z (on top of z-cut)
    #   → folds those cut efficiencies into the integral without biasing seff
    selection        = cfg.get("selection")
    signal_selection = cfg.get("signal_selection")

    sig_branches = list({sig_mass_var, sig_true_z, sig_zcut_var})
    extra_branches = set()
    if signal_selection:
        extra_branches = set(_extract_selection_branches(signal_selection))
    try:
        sig_data = _load_arrays(sig_pattern, sig_tree,
                                sig_branches + list(extra_branches - set(sig_branches)),
                                aliases=aliases, selection=selection)
    except FileNotFoundError as exc:
        logger.error("  Signal MC not found: %s", exc)
        return None

    mass_arr = sig_data[sig_mass_var]
    if sig_mass_unit.upper() == "GEV":
        mass_arr = mass_arr * 1000.0

    mass_mask = (mass_arr >= mass_mev - mass_hw) & (mass_arr <= mass_mev + mass_hw)

    # eff_no_z: mass window only — preselection efficiency, no z-cut or extra cuts
    true_z_all = sig_data[sig_true_z][mass_mask]
    true_z_all = true_z_all[true_z_all <= truth_z_max]

    # eff_z: z-cut AND signal_selection (if any) applied on top of mass window
    sig_mass_slice = {k: v[mass_mask] for k, v in sig_data.items()}
    zcut_arr = sig_mass_slice[sig_zcut_var]
    combined = zcut_arr >= zcut
    if signal_selection:
        combined = combined & _eval_selection(sig_mass_slice, signal_selection)
    true_z_zcut = sig_data[sig_true_z][mass_mask][combined]
    true_z_zcut = true_z_zcut[true_z_zcut <= truth_z_max]

    logger.info(
        "  truth=%d  sig_no_z=%d  sig_z=%d",
        len(truth_z), len(true_z_all), len(true_z_zcut),
    )

    # ---- efficiency histograms -------------------------------------------
    eff_no_z, eff_z, n_truth, n_no_z, n_z = _efficiency_hist(
        truth_z, true_z_all, true_z_zcut, z_edges)

    seff_z_lo = float(cfg.get("seff_z_lo_mm", 0.5))
    seff_z_hi = float(cfg.get("seff_z_hi_mm", 2.5))
    seff = _calc_seff(eff_no_z, n_truth, z_centers, z_lo=seff_z_lo, z_hi=seff_z_hi)
    logger.info("  Seff=%.4f  (z=[%.1f, %.1f] mm)", seff, seff_z_lo, seff_z_hi)

    # ---- eps2 scan -------------------------------------------------------
    log_eps2_min  = float(cfg.get("log_eps2_min",  -10.0))
    log_eps2_max  = float(cfg.get("log_eps2_max",   -6.9))
    log_eps2_step = float(cfg.get("log_eps2_step",   0.01))
    log_eps2_vals = np.arange(
        log_eps2_min,
        log_eps2_max + log_eps2_step * 0.5,
        log_eps2_step,
    )

    rad_frac_expr = cfg["rad_frac_expr"]
    frad          = _eval_poly_str(rad_frac_expr, mass_mev)

    exc_thr    = float(cfg.get("exc_threshold", 2.3))
    beam_energy_fac = float(cfg.get("beam_energy_factor", 3.7 / 10.0))  # (E_beam/10)

    scan = []
    prev_nsig = 0.0
    down_contour_entry = None
    up_contour_entry   = None

    for log_eps2 in log_eps2_vals:
        eps2  = 10.0 ** log_eps2
        gcTau = 8.0 * beam_energy_fac * (1e-8 / eps2) * (100.0 / mass_mev) ** 2
        eff_v = _integrate_effvtx(eff_z, seff, z_centers, gcTau,
                                   z_min=float(cfg.get("integral_z_min_mm", 2.0)))
        apProd = math.pi * 205.5 * eps2 * mass_mev * frad * dndm
        nsig   = apProd * eff_v

        entry = {
            "log_eps2": round(float(log_eps2), 5),
            "eps2":     float(eps2),
            "gcTau_mm": float(gcTau),
            "effVtx":   float(eff_v),
            "apProd":   float(apProd),
            "Nsig":     float(nsig),
        }
        scan.append(entry)

        if prev_nsig < exc_thr <= nsig and down_contour_entry is None:
            down_contour_entry = entry
        if prev_nsig > exc_thr >= nsig and up_contour_entry is None:
            up_contour_entry = entry
        prev_nsig = nsig

    return {
        "mass_mev":    mass_mev,
        "z_cut_mm":    float(zcut),
        "mass_hw_mev": float(mass_hw),
        "dndm":        float(dndm),
        "seff":        float(seff),
        "n_truth":     int(np.sum(n_truth)),
        "n_sel_no_z":  int(np.sum(n_no_z)),
        "n_sel_z":     int(np.sum(n_z)),
        "eps2_scan":   scan,
        "_down_contour": down_contour_entry,
        "_up_contour":   up_contour_entry,
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run(config_path):
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)

    outdir = Path(cfg.get("output_dir", "plots/expected_signal_rate"))
    outdir.mkdir(parents=True, exist_ok=True)
    fmt = cfg.get("output_format", "pdf")

    # z histogram binning
    z_n   = int(cfg.get("z_n_bins", 200))
    z_lo  = float(cfg.get("z_lo_mm", -50.0))
    z_hi  = float(cfg.get("z_hi_mm", 150.0))
    z_edges, z_centers = _make_z_bins(z_n, z_lo, z_hi)

    mass_points_mev = [int(m) for m in cfg["mass_points_mev"]]
    aliases         = cfg.get("aliases", {})

    # ---- background dN/dm ------------------------------------------------
    logger.info("Computing background dN/dm …")
    bkg_mass_bin    = float(cfg.get("bkg_mass_bin_mev", 10.0))
    luminosity_pb   = float(cfg["luminosity_pb"])
    default_tree    = cfg.get("signal_tree", "preselection")
    default_mass_var = cfg.get("signal_mass_variable", "vertex_mass")

    # bkg_selection applies to backgrounds only; selection applies to both
    # bkg+signal.  If only bkg_selection is set, signal MC gets no extra cuts.
    selection     = cfg.get("selection")
    bkg_selection = cfg.get("bkg_selection", selection)
    if bkg_selection:
        logger.info("Background selection: %s", bkg_selection)
    if selection and selection != bkg_selection:
        logger.info("Signal selection:     %s", selection)

    bkg_dndm = _compute_dndm(
        cfg.get("backgrounds", []),
        mass_points_mev, bkg_mass_bin, luminosity_pb,
        default_tree, default_mass_var, aliases=aliases,
        selection=bkg_selection,
    )
    for m, d in zip(mass_points_mev, bkg_dndm):
        logger.info("  mass=%d MeV  dN/dm=%.4g", m, d)

    # ---- per-mass loop ---------------------------------------------------
    mass_results = []
    down_contour = []
    up_contour   = []

    for mass_mev, dndm in zip(mass_points_mev, bkg_dndm):
        logger.info("Processing mass = %d MeV", mass_mev)
        result = _process_mass(mass_mev, dndm, cfg, z_edges, z_centers, aliases=aliases)
        if result is None:
            continue

        dc = result.pop("_down_contour")
        uc = result.pop("_up_contour")

        if dc:
            down_contour.append({"mass_mev": mass_mev, **dc})
        if uc:
            up_contour.append({"mass_mev": mass_mev, **uc})

        mass_results.append(result)

    # ---- assemble contour (up reversed + down) ---------------------------
    up_contour.reverse()
    contour = up_contour + down_contour

    # ---- write JSON ------------------------------------------------------
    output = {
        "luminosity_pb":    luminosity_pb,
        "mass_points":      mass_results,
        "exclusion_contour": contour,
    }
    json_path = outdir / "expected_signal_rate.json"
    with open(json_path, "w") as fh:
        json.dump(output, fh, indent=2)
    logger.info("Results → %s", json_path)

    # ---- write contour text file -----------------------------------------
    contour_txt = outdir / "exclusion_contour.txt"
    with open(contour_txt, "w") as fh:
        for pt in contour:
            fh.write(f"{pt['mass_mev']:.1f}\t{pt['eps2']:.6E}\n")
    logger.info("Contour text → %s", contour_txt)

    # ---- plots -----------------------------------------------------------
    _make_plots(output, outdir, cfg, fmt, z_centers)
    return output


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _make_plots(results, outdir, cfg, fmt, z_centers):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available — skipping plots")
        return

    exc_thr     = float(cfg.get("exc_threshold", 2.3))
    mass_points = results["mass_points"]

    # ---- Nsig vs log(eps2) -----------------------------------------------
    if mass_points:
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.viridis(np.linspace(0, 1, len(mass_points)))
        for mp, color in zip(mass_points, colors):
            scan = mp.get("eps2_scan", [])
            if not scan:
                continue
            log_e = [s["log_eps2"] for s in scan]
            nsig  = [s["Nsig"]     for s in scan]
            ax.semilogy(log_e, np.maximum(nsig, 1e-6), color=color, linewidth=1.2,
                        label=f"{mp['mass_mev']} MeV")
        ax.axhline(exc_thr, color="red", linestyle="--", linewidth=1.5,
                   label=f"$N_{{sig}}={exc_thr}$")
        ax.set_xlabel("$\\log_{10}(\\epsilon^2)$", fontsize=12)
        ax.set_ylabel("Expected $N_{sig}$", fontsize=12)
        ax.legend(loc="upper left", fontsize=7, ncol=3)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(outdir / f"nsig_vs_eps2.{fmt}", bbox_inches="tight")
        plt.close(fig)
        logger.info("Nsig vs eps2 plot saved")

    # ---- Exclusion contour -----------------------------------------------
    contour = results.get("exclusion_contour", [])
    if contour:
        masses  = np.array([pt["mass_mev"]  for pt in contour])
        leps2   = np.array([pt["log_eps2"]  for pt in contour])

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(masses, leps2, "b-", linewidth=2, label="Exclusion contour")
        ax.fill_between(masses, leps2, y2=leps2.max() + 1,
                        alpha=0.15, color="blue", label="Excluded")
        ax.set_xlabel("$m_{A'}$ [MeV]", fontsize=12)
        ax.set_ylabel("$\\log_{10}(\\epsilon^2)$", fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(outdir / f"exclusion_contour.{fmt}", bbox_inches="tight")
        plt.close(fig)
        logger.info("Exclusion contour plot saved")

    # ---- z-cut summary ---------------------------------------------------
    if mass_points:
        masses_z  = [mp["mass_mev"]  for mp in mass_points]
        zcuts     = [mp["z_cut_mm"]  for mp in mass_points]
        dndms_arr = [mp["dndm"]      for mp in mass_points]

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(masses_z, zcuts, "o-")
        axes[0].set_xlabel("$m_{A'}$ [MeV]"); axes[0].set_ylabel("z-cut [mm]")
        axes[0].set_title("z-cut vs mass"); axes[0].grid(True, alpha=0.3)

        axes[1].plot(masses_z, dndms_arr, "s-", color="darkorange")
        axes[1].set_xlabel("$m_{A'}$ [MeV]"); axes[1].set_ylabel("dN/dm [events/MeV]")
        axes[1].set_title("Background rate"); axes[1].grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(outdir / f"summary.{fmt}", bbox_inches="tight")
        plt.close(fig)
        logger.info("Summary plot saved")


# ---------------------------------------------------------------------------
# Reach plot
# ---------------------------------------------------------------------------

def plot_reach(json_path, outdir=None, fmt="pdf", exc_threshold=2.3,
               label=None, title=None):
    """Make a reach plot (ε² vs mass exclusion contour) from a results JSON.

    Interpolates Nsig = exc_threshold crossings per mass to draw smooth
    upper/lower contour arms, fills the excluded region, and saves the figure.

    Parameters
    ----------
    json_path : str or Path
        Path to expected_signal_rate.json produced by run().
    outdir : str or Path, optional
        Output directory (defaults to same directory as json_path).
    fmt : str
        Figure format: 'pdf', 'png', 'svg', etc.
    exc_threshold : float
        Nsig value that defines the exclusion boundary (default 2.3).
    label, title : str, optional
        Extra annotation strings.
    """
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker

    json_path = Path(json_path)
    outdir    = Path(outdir) if outdir else json_path.parent
    outdir.mkdir(parents=True, exist_ok=True)

    with open(json_path) as fh:
        results = json.load(fh)

    mass_points = results["mass_points"]
    lumi_pb     = results.get("luminosity_pb", float("nan"))

    # ---- interpolate exclusion contour per mass --------------------------
    upper_mass, upper_eps2 = [], []  # high-eps2 (prompt) edge
    lower_mass, lower_eps2 = [], []  # low-eps2 (long-lifetime) edge

    for mp in mass_points:
        scan = mp.get("eps2_scan", [])
        if len(scan) < 2:
            continue
        log_e = np.array([s["log_eps2"] for s in scan])
        nsig  = np.array([s["Nsig"]     for s in scan])

        # Find all sign-change crossings of Nsig - exc_threshold
        diff = nsig - exc_threshold
        cross_idx = np.where(np.diff(np.sign(diff)))[0]

        crossings_log = []
        for ci in cross_idx:
            # Linear interpolation in log_eps2
            x0, x1 = log_e[ci], log_e[ci + 1]
            y0, y1 = diff[ci],  diff[ci + 1]
            x_cross = x0 - y0 * (x1 - x0) / (y1 - y0)
            crossings_log.append(x_cross)

        if len(crossings_log) == 0:
            continue
        if len(crossings_log) == 1:
            # Only one crossing — which edge?
            xc = crossings_log[0]
            if nsig.max() > exc_threshold:
                # Assume it's the lower (long-lifetime) edge
                lower_mass.append(mp["mass_mev"])
                lower_eps2.append(10.0 ** xc)
            continue

        # Two crossings: upper (highest log_eps2) and lower (lowest)
        upper_mass.append(mp["mass_mev"])
        upper_eps2.append(10.0 ** max(crossings_log))
        lower_mass.append(mp["mass_mev"])
        lower_eps2.append(10.0 ** min(crossings_log))

    # ---- build closed polygon for fill -----------------------------------
    # Sort by mass
    if upper_mass:
        idx = np.argsort(upper_mass)
        upper_mass = np.array(upper_mass)[idx]
        upper_eps2 = np.array(upper_eps2)[idx]
    if lower_mass:
        idx = np.argsort(lower_mass)
        lower_mass = np.array(lower_mass)[idx]
        lower_eps2 = np.array(lower_eps2)[idx]

    # ---- figure ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 6))

    if len(upper_mass) > 0 and len(lower_mass) > 0:
        # Closed polygon: upper arm forward + lower arm reversed
        poly_mass = np.concatenate([upper_mass, lower_mass[::-1]])
        poly_eps2 = np.concatenate([upper_eps2, lower_eps2[::-1]])
        ax.fill(poly_mass, poly_eps2, alpha=0.25, color="#1f77b4",
                label="Excluded (expected)")
        ax.plot(upper_mass, upper_eps2, "b-", linewidth=2)
        ax.plot(lower_mass, lower_eps2, "b-", linewidth=2)
    elif len(upper_mass) > 0:
        ax.plot(upper_mass, upper_eps2, "b-", linewidth=2,
                label="Exclusion boundary")
    elif len(lower_mass) > 0:
        ax.plot(lower_mass, lower_eps2, "b-", linewidth=2,
                label="Exclusion boundary")

    # ---- also show Nsig colour map (optional background) -----------------
    # Plot Nsig = exc_threshold contour from the full grid as a cross-check
    all_masses, all_loge, all_nsig = [], [], []
    for mp in mass_points:
        for s in mp.get("eps2_scan", []):
            all_masses.append(mp["mass_mev"])
            all_loge.append(s["log_eps2"])
            all_nsig.append(s["Nsig"])

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("$m_{A'}$ [MeV]", fontsize=13)
    ax.set_ylabel("$\\epsilon^2$", fontsize=13)

    _title = title or "A' displaced-vertex expected reach"
    ax.set_title(_title, fontsize=12)

    lumi_str = f"$\\mathcal{{L}} = {lumi_pb:.1f}$ pb$^{{-1}}$"
    if label:
        lumi_str = f"{label},  {lumi_str}"
    ax.text(0.98, 0.97, lumi_str, transform=ax.transAxes,
            ha="right", va="top", fontsize=10)

    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, which="both", alpha=0.25)
    ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.yaxis.set_major_formatter(ticker.LogFormatterSciNotation())

    ax.set_xlim(20, 1500)
    ax.set_ylim(1e-11, 1e-4)

    fig.tight_layout()
    out = outdir / f"reach_plot.{fmt}"
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info("Reach plot → %s", out)
    print(f"Reach plot saved → {out}")
    return out


# ---------------------------------------------------------------------------
# Signal-region event counting
# ---------------------------------------------------------------------------

def count_signal_region(config_path):
    """Count data events passing mass-window + z-cut for each mass point.

    For each background entry with a ``lumi_file`` key the actual data
    luminosity is computed from file run numbers, events are counted in the
    signal region, and the raw count is scaled to the target luminosity.

    Writes ``signal_region_counts.json`` and ``signal_region_counts.<fmt>``
    to the configured output directory.
    """
    from ..sample import compute_luminosity

    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)

    outdir = Path(cfg.get("output_dir", "plots/expected_signal_rate"))
    outdir.mkdir(parents=True, exist_ok=True)
    fmt = cfg.get("output_format", "pdf")

    mass_points_mev = [int(m) for m in cfg["mass_points_mev"]]
    aliases         = cfg.get("aliases", {})
    luminosity_pb   = float(cfg["luminosity_pb"])
    z_var_default   = cfg.get("signal_z_cut_variable", "vertex_z")
    selection       = cfg.get("selection")
    if selection:
        logger.info("Applying selection: %s", selection)

    all_counts = []

    for bkg in cfg.get("backgrounds", []):
        if "lumi_file" not in bkg:
            logger.warning("Background '%s' has no lumi_file — skipping count.",
                           bkg.get("name", bkg.get("dir_pattern", "?")))
            continue

        pattern   = bkg["dir_pattern"]
        tree_name = bkg.get("tree", cfg.get("signal_tree", "preselection"))
        mass_var  = bkg.get("mass_variable", cfg.get("signal_mass_variable", "vertex_mass"))
        z_var     = bkg.get("z_variable", z_var_default)
        unit      = bkg.get("mass_unit", "GeV")
        name      = bkg.get("name", pattern)

        logger.info("Counting events in '%s' …", name)

        data_lumi_pb = compute_luminosity([pattern], bkg["lumi_file"])
        if data_lumi_pb <= 0:
            logger.error("Data lumi is zero for '%s' — skipping.", name)
            continue
        scale = luminosity_pb / data_lumi_pb
        logger.info("  data lumi=%.4f pb^-1  target=%.1f pb^-1  scale=%.4f",
                    data_lumi_pb, luminosity_pb, scale)

        branches = list({mass_var, z_var})
        try:
            data = _load_arrays(pattern, tree_name, branches, aliases=aliases,
                                selection=selection)
        except FileNotFoundError as exc:
            logger.error("  Files not found: %s", exc)
            continue

        mass_arr = data[mass_var]
        if unit.upper() == "GEV":
            mass_arr = mass_arr * 1000.0
        z_arr = data[z_var]

        hw_sigmas = float(cfg.get("mass_window_hw_sigmas", 1.4))

        for mass_mev in mass_points_mev:
            zcut     = _get_zcut(cfg, mass_mev)
            mres     = _eval_poly_str(cfg["mass_res_expr"], mass_mev)
            mass_hw  = hw_sigmas * mres  # MeV

            mask  = (
                (mass_arr >= mass_mev - mass_hw) &
                (mass_arr <= mass_mev + mass_hw) &
                (z_arr    >= zcut)
            )
            n_raw      = int(np.sum(mask))
            n_scaled   = n_raw * scale
            n_scaled_err = math.sqrt(max(n_raw, 1)) * scale

            logger.info(
                "  mass=%d MeV  zcut=%.2f mm  hw=%.2f MeV  n_raw=%d  n_scaled=%.2f ± %.2f",
                mass_mev, zcut, mass_hw, n_raw, n_scaled, n_scaled_err,
            )
            all_counts.append({
                "background":  name,
                "mass_mev":    mass_mev,
                "z_cut_mm":    float(zcut),
                "mass_hw_mev": float(mass_hw),
                "n_raw":       n_raw,
                "n_scaled":    float(n_scaled),
                "n_scaled_err": float(n_scaled_err),
            })

    output = {"luminosity_pb": luminosity_pb, "counts": all_counts}
    json_path = outdir / "signal_region_counts.json"
    with open(json_path, "w") as fh:
        json.dump(output, fh, indent=2)
    logger.info("Counts → %s", json_path)

    _plot_counts(output, outdir, fmt)
    return output


def _plot_counts(results, outdir, fmt="pdf"):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available — skipping plots")
        return

    lumi_pb = results.get("luminosity_pb", float("nan"))
    counts  = results.get("counts", [])
    if not counts:
        logger.warning("No count results to plot")
        return

    # Group by background name
    by_bkg = {}
    for entry in counts:
        bname = entry["background"]
        if bname not in by_bkg:
            by_bkg[bname] = {"mass_mev": [], "n_scaled": [], "n_scaled_err": []}
        by_bkg[bname]["mass_mev"].append(entry["mass_mev"])
        by_bkg[bname]["n_scaled"].append(entry["n_scaled"])
        by_bkg[bname]["n_scaled_err"].append(entry["n_scaled_err"])

    fig, ax = plt.subplots(figsize=(9, 5))
    for bname, d in by_bkg.items():
        masses = np.array(d["mass_mev"])
        n_sc   = np.array(d["n_scaled"])
        n_err  = np.array(d["n_scaled_err"])
        ax.errorbar(masses, n_sc, yerr=n_err, fmt="o-", capsize=4, label=bname)

    ax.set_xlabel("$m_{A'}$ [MeV]", fontsize=12)
    ax.set_ylabel("Events in signal region", fontsize=12)
    ax.set_title("Data events passing mass window + z-cut", fontsize=11)
    ax.text(0.98, 0.97,
            f"$\\mathcal{{L}} = {lumi_pb:.1f}$ pb$^{{-1}}$",
            transform=ax.transAxes, ha="right", va="top", fontsize=10)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    if min(d["n_scaled"]) > 0:
        ax.set_yscale("log")
    fig.tight_layout()
    out = outdir / f"signal_region_counts.{fmt}"
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info("Counts plot → %s", out)
    print(f"Counts plot saved → {out}")


# ---------------------------------------------------------------------------
# Comparison with reference JSON (e.g. Sarah's results)
# ---------------------------------------------------------------------------

def compare_with_reference(our_json_path, ref_json_path, outdir=None, fmt="pdf"):
    """Compare our signal yields with a reference JSON (Sarah's format).

    The reference JSON is expected to have the structure::

        { "ap70MeV": {"eps2": [...], "yields": [...]}, ... }

    This function:
      1. Interpolates our Nsig (from expected_signal_rate.json) to the
         reference eps2 grid (log-log interpolation).
      2. Writes ``our_yields.json`` in the same format as the reference.
      3. Writes ``comparison_yields.json`` with both sets of yields.
      4. Saves per-mass comparison plots and a ratio summary plot.
    """
    import matplotlib.pyplot as plt

    our_json_path = Path(our_json_path)
    ref_json_path = Path(ref_json_path)
    outdir = Path(outdir) if outdir else our_json_path.parent
    outdir.mkdir(parents=True, exist_ok=True)

    with open(our_json_path) as fh:
        our_data = json.load(fh)
    with open(ref_json_path) as fh:
        ref_data = json.load(fh)

    # Index our mass points by mass
    our_by_mass = {}
    for mp in our_data.get("mass_points", []):
        key = f"ap{mp['mass_mev']}MeV"
        scan = mp.get("eps2_scan", [])
        if scan:
            our_by_mass[key] = {
                "eps2": np.array([s["eps2"] for s in scan]),
                "nsig": np.array([s["Nsig"] for s in scan]),
            }

    our_yields_out  = {}  # our Nsig at ref eps2 grid — Sarah's format
    comparison_out  = {}  # both curves + ratio

    common_keys = sorted(set(our_by_mass) & set(ref_data))
    logger.info("Comparing %d common mass points: %s", len(common_keys), common_keys)

    # ---- per-mass comparison plots ----------------------------------------
    n_cols = 4
    n_rows = math.ceil(len(common_keys) / n_cols)
    fig_all, axes_all = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    axes_flat = axes_all.flatten() if hasattr(axes_all, "flatten") else [axes_all]

    for ax_i, key in enumerate(common_keys):
        ref_eps2   = np.array(ref_data[key]["eps2"])
        ref_yields = np.array(ref_data[key]["yields"])

        our_eps2   = our_by_mass[key]["eps2"]
        our_nsig   = our_by_mass[key]["nsig"]

        # log-log interpolation to ref grid
        log_our_e  = np.log10(our_eps2)
        log_our_n  = np.where(our_nsig > 0, np.log10(our_nsig), np.nan)
        log_ref_e  = np.log10(ref_eps2)

        # Only interpolate where we have valid (finite) nsig
        valid = np.isfinite(log_our_n)
        if valid.sum() < 2:
            logger.warning("%s: not enough valid Nsig points for interpolation", key)
            continue

        our_interp = np.full(len(ref_eps2), np.nan)
        in_range   = (log_ref_e >= log_our_e[valid][0]) & (log_ref_e <= log_our_e[valid][-1])
        our_interp[in_range] = 10.0 ** np.interp(
            log_ref_e[in_range], log_our_e[valid], log_our_n[valid]
        )

        our_yields_out[key] = {
            "eps2":   ref_eps2.tolist(),
            "yields": [float(v) if np.isfinite(v) else 0.0 for v in our_interp],
        }

        # ratio where both are positive
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(
                (ref_yields > 0) & np.isfinite(our_interp) & (our_interp > 0),
                our_interp / ref_yields,
                np.nan,
            )

        comparison_out[key] = {
            "eps2":         ref_eps2.tolist(),
            "yields_ours":  [float(v) if np.isfinite(v) else 0.0 for v in our_interp],
            "yields_sarah": ref_yields.tolist(),
            "ratio":        [float(v) if np.isfinite(v) else None for v in ratio],
        }

        # subplot
        ax = axes_flat[ax_i]
        ax.loglog(ref_eps2,  ref_yields,  "r-",  linewidth=1.5, label="Sarah")
        ax.loglog(our_eps2,  np.maximum(our_nsig, 1e-30), "b--", linewidth=1.5,
                  label="Ours", alpha=0.85)
        mass_mev = int(key.replace("ap", "").replace("MeV", ""))
        ax.set_title(f"{mass_mev} MeV", fontsize=10)
        ax.set_xlabel("$\\epsilon^2$", fontsize=9)
        ax.set_ylabel("$N_{sig}$", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(True, which="both", alpha=0.25)

    for ax in axes_flat[len(common_keys):]:
        ax.set_visible(False)

    fig_all.suptitle("Signal yield comparison: Ours vs Sarah", fontsize=13)
    fig_all.tight_layout()
    fig_all.savefig(outdir / f"comparison_all_masses.{fmt}", bbox_inches="tight", dpi=150)
    plt.close(fig_all)
    logger.info("Comparison grid plot saved")

    # ---- ratio summary plot -----------------------------------------------
    fig_r, ax_r = plt.subplots(figsize=(9, 5))
    for key in common_keys:
        if key not in comparison_out:
            continue
        cmp = comparison_out[key]
        eps2  = np.array(cmp["eps2"])
        ratio = np.array([v if v is not None else np.nan for v in cmp["ratio"]])
        mass_mev = int(key.replace("ap", "").replace("MeV", ""))
        ax_r.semilogx(eps2, ratio, linewidth=1.2, label=f"{mass_mev} MeV")

    ax_r.axhline(1.0, color="k", linestyle="--", linewidth=1.0, label="ratio = 1")
    ax_r.set_xlabel("$\\epsilon^2$", fontsize=12)
    ax_r.set_ylabel("Ours / Sarah", fontsize=12)
    ax_r.set_title("Signal yield ratio (Ours / Sarah)", fontsize=12)
    ax_r.legend(fontsize=7, ncol=4)
    ax_r.set_ylim(0, 3)
    ax_r.grid(True, which="both", alpha=0.25)
    fig_r.tight_layout()
    fig_r.savefig(outdir / f"comparison_ratio.{fmt}", bbox_inches="tight", dpi=150)
    plt.close(fig_r)
    logger.info("Ratio plot saved")

    # ---- write JSONs -------------------------------------------------------
    our_yields_path = outdir / "our_yields.json"
    with open(our_yields_path, "w") as fh:
        json.dump(our_yields_out, fh, indent=2)
    logger.info("Our yields → %s", our_yields_path)

    cmp_path = outdir / "comparison_yields.json"
    with open(cmp_path, "w") as fh:
        json.dump(comparison_out, fh, indent=2)
    logger.info("Comparison → %s", cmp_path)

    print(f"our_yields.json → {our_yields_path}")
    print(f"comparison_yields.json → {cmp_path}")

    # ---- print ratio table ------------------------------------------------
    header = f"{'Mass':>8}  {'eps2_at_peak':>14}  {'ratio_at_peak':>14}  {'ratio_range':>20}"
    print("\n" + header)
    print("-" * len(header))
    for key in common_keys:
        if key not in comparison_out:
            continue
        cmp   = comparison_out[key]
        ratio = np.array([v if v is not None else np.nan for v in cmp["ratio"]])
        eps2  = np.array(cmp["eps2"])
        mass_mev = int(key.replace("ap", "").replace("MeV", ""))
        ref_yields = np.array(cmp["yields_sarah"])

        peak_i = np.argmax(ref_yields)
        r_peak = ratio[peak_i] if np.isfinite(ratio[peak_i]) else float("nan")
        valid_r = ratio[np.isfinite(ratio)]
        r_range = f"{valid_r.min():.3f}–{valid_r.max():.3f}" if len(valid_r) else "n/a"
        print(f"{mass_mev:>6} MeV  {eps2[peak_i]:>14.3e}  {r_peak:>14.4f}  {r_range:>20}")

    return {"our_yields": our_yields_out, "comparison": comparison_out}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    pkg_logger = logging.getLogger("hpsplot")
    pkg_logger.setLevel(logging.INFO)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", help="YAML config file (omit with --plot/--compare)")
    parser.add_argument("--plot", metavar="JSON",
                        help="Skip recomputation; plot reach from an existing JSON file")
    parser.add_argument("--count", action="store_true",
                        help="Count data events passing mass window + z-cut per mass point")
    parser.add_argument("--compare", metavar="REF_JSON",
                        help="Compare our results JSON (--config or first arg) with a reference JSON")
    parser.add_argument("--our-json", metavar="OUR_JSON",
                        help="Path to our expected_signal_rate.json (used with --compare)")
    parser.add_argument("--outdir", help="Output directory for reach plot (with --plot)")
    parser.add_argument("--format", default="pdf", dest="fmt",
                        help="Figure format (default: pdf)")
    parser.add_argument("--label", help="Extra label string on the plot")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    if args.verbose:
        pkg_logger.setLevel(logging.DEBUG)

    if args.plot:
        plot_reach(args.plot, outdir=args.outdir, fmt=args.fmt, label=args.label)
    elif args.compare:
        our_json = args.our_json
        if our_json is None and args.config:
            # Run the analysis first, then compare
            result = run(args.config)
            cfg_path = Path(args.config)
            with open(cfg_path) as fh:
                cfg = yaml.safe_load(fh)
            outdir = Path(cfg.get("output_dir", "plots/expected_signal_rate"))
            our_json = str(outdir / "expected_signal_rate.json")
        if our_json is None:
            parser.error("--compare requires either --our-json or a config argument")
        compare_with_reference(our_json, args.compare,
                               outdir=args.outdir, fmt=args.fmt)
    elif args.count and args.config:
        count_signal_region(args.config)
    elif args.config:
        run(args.config)
    else:
        parser.error("Provide a config YAML, --plot <json>, or --compare <ref_json>")


if __name__ == "__main__":
    main()
