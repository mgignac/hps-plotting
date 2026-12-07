"""Step 1 of the analysis workflow: signal normalization.

Computes expected signal yields in a user-defined normalization region and
writes results to a cacheable JSON file.  Downstream steps (signal_overlay,
abcd with signal_norm_json) read this file instead of recomputing.

JSON schema (top level)::

    {
      "meta": { "norm_region", "mass_window_half_width", ... },
      "signal": {
        "<scan_label>": {
          "ap_mass": float,
          "eps2": float,
          "signal_type": str,          # "aprime" or "simp"
          "norm_region": str,
          "per_mass_gev": {
            "<mass_center_str>": {
              "n_data": float,
              "n_signal_expected": float,  # Eq. 4 yield in norm_region
              "f_rad": float,
              "A_rad": float or null,
              "rho_frac": float or null,
              "phi_frac": float or null,
              "bf_vis": float or null,
              "regions": {
                "<region_name>": {
                  "n_mc": float,        # lifetime-weighted MC in mass window
                  "acceptance": float,  # n_mc_region / n_mc_norm_region
                  "n_signal": float     # n_signal_expected * acceptance
                }
              }
            }
          }
        }
      }
    }
"""

import json
import logging
import math
import numpy as np
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

from ..utils import safe_evaluate, extract_branch_names
from ..region import Region
from ..signal_scaling import sarah_prompt_yield
from ..plotting.abcd import _load_sample_raw, _eval_rad_frac, _count_analytic_eps2_scan


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_signal_norm(plot_cfg, config, samples_map, region_map,
                    outdir, ann_scorer=None):
    """Execute the signal normalization step for one ``signal_norm`` plot.

    Parameters
    ----------
    plot_cfg : PlotConfig
    config : Config
    samples_map : dict  — sample name → SampleConfig
    region_map : dict   — region name → RegionConfig
    outdir : str        — base output directory (JSON path resolved relative to this)
    ann_scorer : tuple or None

    Returns
    -------
    dict
        Full JSON payload (also written to disk).
    """
    sn_cfg   = plot_cfg.signal_norm
    out_path = Path(sn_cfg.output_json)
    if not out_path.is_absolute():
        out_path = Path(outdir) / out_path

    if sn_cfg.use_cached and out_path.exists():
        logger.info("signal_norm '%s': using cached %s", plot_cfg.name, out_path)
        with open(out_path) as f:
            return json.load(f)

    logger.info("signal_norm '%s': computing signal normalization…", plot_cfg.name)

    # ---- mass grid -------------------------------------------------------
    mass_centers = np.arange(
        sn_cfg.mass_scan_min,
        sn_cfg.mass_scan_max + sn_cfg.mass_scan_step * 0.5,
        sn_cfg.mass_scan_step,
    )
    snhw    = sn_cfg.mass_window_half_width
    delta_m = 2.0 * snhw

    # ---- regions ---------------------------------------------------------
    norm_region_name = sn_cfg.norm_region or (
        plot_cfg.regions[0] if plot_cfg.regions else "")
    norm_region_cfg = region_map.get(norm_region_name)
    if norm_region_cfg is None:
        logger.error("signal_norm '%s': norm_region '%s' not found.", plot_cfg.name, norm_region_name)
        return {}
    norm_region = Region(norm_region_cfg)

    other_region_names = [r for r in plot_cfg.regions if r != norm_region_name]
    other_regions = {
        rn: Region(region_map[rn])
        for rn in other_region_names if rn in region_map
    }

    # ---- scaling polynomials ---------------------------------------------
    rad_frac = (sn_cfg.scaling_rad_frac
                if sn_cfg.scaling_rad_frac is not None
                else config.scaling_rad_frac)
    rad_acceptance = (sn_cfg.scaling_rad_acceptance
                      if sn_cfg.scaling_rad_acceptance is not None
                      else config.scaling_rad_acceptance)

    # ---- sample classification -------------------------------------------
    data_names   = [n for n in plot_cfg.samples
                    if samples_map.get(n) and samples_map[n].sample_type == "data"]
    signal_names = [n for n in plot_cfg.samples
                    if samples_map.get(n) and samples_map[n].sample_type == "signal"]

    effective_aliases = dict(config.aliases)

    # ---- collect all branches needed across all samples -----------------
    all_branches = set()
    all_branches |= extract_branch_names(sn_cfg.mass_variable)
    all_branches |= extract_branch_names(norm_region_cfg.selection)
    for rn in other_region_names:
        if rn in region_map:
            all_branches |= extract_branch_names(region_map[rn].selection)
    for sname in signal_names:
        sc = samples_map[sname]
        if sc.selection:
            all_branches |= extract_branch_names(sc.selection)
        if sc.eps2_scan and not sc.eps2_scan.analytic:
            all_branches |= extract_branch_names(sc.eps2_scan.z_branch)
            all_branches |= extract_branch_names(sc.eps2_scan.betagamma_branch)
            all_branches |= extract_branch_names(sc.eps2_scan.base_weight)

    # ---- count N_data in norm_region per mass bin -----------------------
    n_data_per_mass = np.zeros(len(mass_centers))
    for dname in data_names:
        dc  = samples_map[dname]
        raw = _load_sample_raw(dname, dc, None, all_branches, effective_aliases,
                               config.luminosity, ann_scorer)
        dmask = norm_region.apply(raw["data"])
        if dc.selection:
            dmask &= np.asarray(safe_evaluate(dc.selection, raw["data"]), dtype=bool)
        mass_d = np.asarray(
            safe_evaluate(sn_cfg.mass_variable, raw["data"], mask=dmask), dtype=float)
        for i, mc in enumerate(mass_centers):
            n_data_per_mass[i] += float(
                np.sum((mass_d >= mc - snhw) & (mass_d <= mc + snhw)))

    _log_data_counts(norm_region_name, snhw, mass_centers, n_data_per_mass)

    # ---- fake ABCDConfig for the analytic path ---------------------------
    from ..config import ABCDConfig
    fake_abcd = ABCDConfig(
        mass_variable   = sn_cfg.mass_variable,
        z_variable      = "0",
        mass_window_half_width = snhw,
        signal_norm_hw  = snhw,
        z_signal_min    = 0.0,
        z_signal_max    = 1.0e9,
        z_control_min   = 0.0,
        z_control_max   = 0.0,
    )

    # ---- process each signal sample -------------------------------------
    result_signal = {}

    for sname in signal_names:
        sc = samples_map[sname]
        if sc.eps2_scan is None and not sc.weight_scan:
            logger.debug("signal_norm: '%s' has no eps2_scan/weight_scan — skipping.", sname)
            continue

        if sc.eps2_scan is not None and sc.eps2_scan.analytic:
            _process_analytic_signal(
                sc, norm_region_name, other_region_names,
                mass_centers, fake_abcd,
                rad_frac, rad_acceptance, n_data_per_mass,
                result_signal,
            )
        else:
            _process_mc_signal(
                sname, sc,
                norm_region, norm_region_name,
                other_regions, other_region_names,
                all_branches, effective_aliases,
                config.luminosity, ann_scorer,
                sn_cfg.mass_variable, mass_centers, snhw, delta_m,
                n_data_per_mass, rad_frac, rad_acceptance,
                result_signal,
            )

    # ---- write JSON ------------------------------------------------------
    output = {
        "meta": {
            "generated":                  datetime.now().isoformat(timespec="seconds"),
            "norm_region":                norm_region_name,
            "mass_variable":              sn_cfg.mass_variable,
            "mass_scan_min_gev":          sn_cfg.mass_scan_min,
            "mass_scan_max_gev":          sn_cfg.mass_scan_max,
            "mass_scan_step_gev":         sn_cfg.mass_scan_step,
            "mass_window_half_width_gev": snhw,
            "other_regions":              other_region_names,
        },
        "signal": result_signal,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    logger.info("signal_norm: JSON written → %s", out_path)
    return output


# ---------------------------------------------------------------------------
# Analytic signal path
# ---------------------------------------------------------------------------

def _process_analytic_signal(
    sc, norm_region_name, other_region_names,
    mass_centers, fake_abcd,
    rad_frac, rad_acceptance, n_data_per_mass,
    result_signal,
):
    """Compute analytic (no-MC-arrays) signal yields via _count_analytic_eps2_scan."""
    scan_results = _count_analytic_eps2_scan(
        sc, norm_region_name, list(mass_centers), fake_abcd,
        rad_frac, n_data_per_mass, rad_acceptance=rad_acceptance,
    )
    for sr in scan_results:
        label  = sr["label"]
        steps  = sr.get("steps", {})
        per_mass = {}

        for i, mc in enumerate(mass_centers):
            mc_key  = f"{mc:.4f}"
            n_sig_i = float(sr["nsig"][i])

            entry = {
                "n_data":            round(float(n_data_per_mass[i]), 4),
                "n_signal_expected": _r8(n_sig_i),
                "f_rad":             _r8_arr(steps.get("f_rad"), i),
                "regions": {
                    norm_region_name: {
                        "n_mc":       1.0,
                        "acceptance": 1.0,
                        "n_signal":   _r8(n_sig_i),
                    }
                },
            }
            _maybe_add(entry, "A_rad",    steps.get("A_rad"),    i, nan_to_null=True)
            _maybe_add(entry, "rho_frac", steps.get("rho_frac"), i)
            _maybe_add(entry, "phi_frac", steps.get("phi_frac"), i)
            _maybe_add(entry, "bf_vis",   steps.get("bf_vis"),   i)

            # Other regions: no MC available for analytic samples
            for rn in other_region_names:
                entry["regions"][rn] = {"n_mc": None, "acceptance": None, "n_signal": None}

            per_mass[mc_key] = entry

        result_signal[label] = {
            "ap_mass":      sr.get("ap_mass"),
            "eps2":         sr.get("eps2"),
            "signal_type":  sr.get("signal_type", "aprime"),
            "norm_region":  norm_region_name,
            "per_mass_gev": per_mass,
        }
        logger.info(
            "  analytic '%s' eps2=%.3g: yields computed for %d mass bins.",
            label, sr.get("eps2", float("nan")), len(mass_centers),
        )


# ---------------------------------------------------------------------------
# MC signal path
# ---------------------------------------------------------------------------

def _process_mc_signal(
    sname, sc,
    norm_region, norm_region_name,
    other_regions, other_region_names,
    all_branches, effective_aliases, luminosity, ann_scorer,
    mass_variable, mass_centers, snhw, delta_m,
    n_data_per_mass, rad_frac, rad_acceptance,
    result_signal,
):
    """Count MC signal yields in norm_region and other regions.

    Supports A' single-exponential eps2_scan.  SIMP MC should use
    analytic: true in the config.
    """
    es      = sc.eps2_scan
    ap_mass = sc.ap_mass
    if es is None or ap_mass is None:
        logger.warning("signal_norm: MC sample '%s' missing eps2_scan/ap_mass — skipping.", sname)
        return

    ap_mass_mev = ap_mass * 1000.0
    raw         = _load_sample_raw(sname, sc, None, all_branches, effective_aliases,
                                   luminosity, ann_scorer)
    total_scale = raw["total_scale"]

    def _mask_and_eval(region_obj, branch):
        mask = region_obj.apply(raw["data"])
        if sc.selection:
            mask &= np.asarray(safe_evaluate(sc.selection, raw["data"]), dtype=bool)
        return mask, np.asarray(safe_evaluate(branch, raw["data"], mask=mask), dtype=float)

    # Cache region masks (computed once)
    norm_mask, norm_mass = _mask_and_eval(norm_region, mass_variable)
    other_masks = {
        rn: _mask_and_eval(ro, mass_variable)
        for rn, ro in other_regions.items()
    }

    for eps2 in es.eps2_values:
        ctau_mm = 8.109e-8 / (eps2 * ap_mass_mev) if ap_mass_mev > 0 else float("inf")

        # ---- norm_region lifetime weights --------------------------------
        z_n  = np.asarray(safe_evaluate(es.z_branch,          raw["data"], mask=norm_mask), dtype=float)
        bg_n = np.asarray(safe_evaluate(es.betagamma_branch,  raw["data"], mask=norm_mask), dtype=float)
        bw_n = np.asarray(safe_evaluate(es.base_weight,       raw["data"], mask=norm_mask), dtype=float)
        w_n  = _aprime_weights(z_n, bg_n, bw_n, ctau_mm, es.gen_length_mm,
                               es.target_z_mm, total_scale)
        n_total_norm = float(np.sum(w_n))

        # N_mc in norm_region per mass bin (mass window applied to event masses)
        n_mc_norm = np.array([
            float(np.sum(w_n[(norm_mass >= mc - snhw) & (norm_mass <= mc + snhw)]))
            for mc in mass_centers
        ])

        # ---- other regions -----------------------------------------------
        n_mc_other = {}  # rn → per-mass-bin array
        for rn, (rmask, rmass) in other_masks.items():
            z_r  = np.asarray(safe_evaluate(es.z_branch,         raw["data"], mask=rmask), dtype=float)
            bg_r = np.asarray(safe_evaluate(es.betagamma_branch, raw["data"], mask=rmask), dtype=float)
            bw_r = np.asarray(safe_evaluate(es.base_weight,      raw["data"], mask=rmask), dtype=float)
            w_r  = _aprime_weights(z_r, bg_r, bw_r, ctau_mm, es.gen_length_mm,
                                   es.target_z_mm, total_scale)
            n_mc_other[rn] = np.array([
                float(np.sum(w_r[(rmass >= mc - snhw) & (rmass <= mc + snhw)]))
                for mc in mass_centers
            ])

        # ---- Eq. 4 yield per mass bin ------------------------------------
        nsig = np.zeros(len(mass_centers))
        for i, mc in enumerate(mass_centers):
            if n_data_per_mass[i] <= 0 or n_total_norm <= 0:
                continue
            f_rv       = _eval_rad_frac(rad_frac, mc)
            n_expected = sarah_prompt_yield(ap_mass, eps2, n_data_per_mass[i], delta_m, f_rv)
            if rad_acceptance is not None:
                a_rad = _eval_rad_frac(rad_acceptance, mc)
                if a_rad > 0:
                    n_expected /= a_rad
            nsig[i] = n_mc_norm[i] * (n_expected / n_total_norm)

        # ---- assemble per-mass dict --------------------------------------
        label    = f"{sc.name}_ap_eps2_{eps2:.3e}"
        per_mass = {}
        for i, mc in enumerate(mass_centers):
            mc_key = f"{mc:.4f}"
            f_rv   = _eval_rad_frac(rad_frac, mc)
            regions_entry = {
                norm_region_name: {
                    "n_mc":       _r8(n_mc_norm[i]),
                    "acceptance": 1.0,
                    "n_signal":   _r8(nsig[i]),
                }
            }
            for rn in other_region_names:
                nmc_r = n_mc_other.get(rn, np.zeros(len(mass_centers)))[i]
                acc_r = nmc_r / n_mc_norm[i] if n_mc_norm[i] > 0 else 0.0
                regions_entry[rn] = {
                    "n_mc":       _r8(nmc_r),
                    "acceptance": round(acc_r, 8),
                    "n_signal":   _r8(nsig[i] * acc_r),
                }
            per_mass[mc_key] = {
                "n_data":            round(float(n_data_per_mass[i]), 4),
                "n_signal_expected": _r8(nsig[i]),
                "f_rad":             round(float(f_rv), 8),
                "regions":           regions_entry,
            }

        result_signal[label] = {
            "ap_mass":      ap_mass,
            "eps2":         eps2,
            "signal_type":  sc.signal_type,
            "norm_region":  norm_region_name,
            "per_mass_gev": per_mass,
        }
        logger.info(
            "  MC '%s' eps2=%.3g: ctau=%.3g mm  n_total_norm=%.4g",
            label, eps2, ctau_mm, n_total_norm,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _log_data_counts(norm_region_name, snhw, mass_centers, n_data_per_mass):
    logger.info(
        "signal_norm: N_data in norm_region='%s' (hw=%.4f GeV):", norm_region_name, snhw)
    for mc, nd in zip(mass_centers, n_data_per_mass):
        if nd > 0:
            logger.debug("  m=%.1f MeV → N_data=%.0f", mc * 1000, nd)


def _aprime_weights(z_arr, bg_arr, bw_arr, ctau_mm, gen_length_mm, target_z_mm, total_scale):
    """Per-event A' exponential lifetime weights (same formula as abcd.py)."""
    dz = z_arr - target_z_mm
    L  = bg_arr * ctau_mm
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        w = np.where((dz >= 0) & (L > 0),
                     bw_arr * gen_length_mm * np.exp(-dz / L) / L,
                     0.0)
    return np.where(np.isfinite(w) & (w >= 0), w, 0.0) * total_scale


def _r8(v):
    """Round a float to 8 decimal places."""
    return round(float(v), 8)


def _r8_arr(arr, i):
    """Extract element i from arr (or scalar) and round to 8 dp; return None if arr is None."""
    if arr is None:
        return None
    v = float(arr[i]) if hasattr(arr, "__len__") else float(arr)
    return round(v, 8)


def _maybe_add(d, key, val, i, nan_to_null=False):
    """Add key to dict d from scalar or array val; skip if None."""
    if val is None:
        return
    v = float(val[i]) if hasattr(val, "__len__") else float(val)
    if nan_to_null and math.isnan(v):
        return
    d[key] = round(v, 6)
