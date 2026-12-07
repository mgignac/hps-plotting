"""Step 2 of the analysis workflow: signal overlay plots.

Shows signal MC against data and background MC in the normalization region,
without any mass requirement on the events.  Signal is scaled so its integral
in [mass_to_show ± half_width] matches the Eq. 4 expected yield read from the
Step 1 signal_norm JSON.  Multiple ε² values may be shown on the same plot.
"""

import copy
import json
import logging
import math
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)

from ..config import SampleConfig
from ..utils import safe_evaluate, extract_branch_names
from ..region import Region
from ..histogram import HistogramData, fill_histogram
from ..plotting.stack import plot_stack
from ..plotting.abcd import _load_sample_raw


# Matplotlib-friendly color cycle for eps2 scan lines
_EPS2_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#17becf",
]


def run_signal_overlay(plot_cfg, config, results, samples_map, region_map, hist_map,
                       outdir, ann_scorer=None):
    """Execute the signal overlay step for one ``signal_overlay`` plot."""
    so_cfg = plot_cfg.signal_overlay

    # Resolve eps2 list (eps2_values takes priority over deprecated eps2_to_show)
    eps2_list = list(so_cfg.eps2_values) if so_cfg.eps2_values else (
        [so_cfg.eps2_to_show] if so_cfg.eps2_to_show is not None else []
    )
    if not eps2_list:
        logger.error("signal_overlay '%s': no eps2_values specified.", plot_cfg.name)
        return

    # ---- load normalization JSON -----------------------------------------
    json_path = Path(so_cfg.signal_norm_json)
    if not json_path.is_absolute():
        json_path = Path(outdir) / json_path
    if not json_path.exists():
        logger.error("signal_overlay '%s': JSON not found: %s", plot_cfg.name, json_path)
        return

    with open(json_path) as f:
        norm_data = json.load(f)

    meta             = norm_data.get("meta", {})
    json_hw          = float(meta.get("mass_window_half_width_gev", 0.0005))
    norm_region_name = meta.get("norm_region", "")
    mass_variable    = so_cfg.mass_variable or meta.get("mass_variable", "")

    norm_region_cfg = region_map.get(norm_region_name)
    if norm_region_cfg is None:
        logger.error(
            "signal_overlay '%s': norm_region '%s' from JSON not found in config.",
            plot_cfg.name, norm_region_name,
        )
        return

    # The display region is where data/BG MC histograms live and where signal
    # events are selected.  It defaults to the first entry in plot_cfg.regions
    # so signal and data are shown in the same region.  If that region is not
    # found we fall back to norm_region (old behaviour).
    # n_signal for the display region already incorporates the efficiency factor
    # n_mc_display / n_mc_norm from the signal_norm JSON, so the signal yield
    # is correctly reduced relative to the loose normalization region.
    display_region_name = plot_cfg.regions[0] if plot_cfg.regions else norm_region_name
    display_region_cfg  = region_map.get(display_region_name)
    if display_region_cfg is None:
        logger.warning(
            "signal_overlay '%s': display region '%s' not found — falling back to norm_region '%s'.",
            plot_cfg.name, display_region_name, norm_region_name,
        )
        display_region_name = norm_region_name
        display_region_cfg  = norm_region_cfg

    signal_names = [n for n in plot_cfg.samples
                    if samples_map.get(n) and samples_map[n].sample_type == "signal"]
    non_signal_names = [n for n in plot_cfg.samples if n not in signal_names]

    aliases = dict(config.aliases)

    # ---- build virtual entries: one per (signal_sample × eps2) -----------
    # virtual_name → {"sample_cfg": SampleConfig, "hists": {hist_name: HistogramData}}
    virtual_entries = {}   # ordered dict equivalent (Python 3.7+)
    virtual_order   = []   # insertion order preserved for legend

    for sname in signal_names:
        sc = samples_map[sname]

        has_mc = bool(sc.directories and any(d.strip() for d in sc.directories))
        if not has_mc:
            logger.warning(
                "signal_overlay: '%s' has no MC directory — "
                "analytic samples cannot produce shaped histograms; skipping.", sname)
            continue

        es = sc.eps2_scan
        if es is None:
            logger.warning("signal_overlay: '%s' has no eps2_scan — skipping.", sname)
            continue

        ap_mass_mev = (sc.ap_mass or 0.0) * 1000.0
        if ap_mass_mev <= 0:
            logger.warning("signal_overlay: '%s' has no ap_mass — skipping.", sname)
            continue

        mass_show = so_cfg.mass_to_show if so_cfg.mass_to_show is not None else (sc.ap_mass or 0.0)

        # Collect all branches needed (once per sample, covers all eps2 values)
        branches = set()
        branches |= extract_branch_names(es.z_branch)
        branches |= extract_branch_names(es.betagamma_branch)
        branches |= extract_branch_names(es.base_weight)
        branches |= extract_branch_names(display_region_cfg.selection)
        if sc.selection:
            branches |= extract_branch_names(sc.selection)
        if mass_variable:
            branches |= extract_branch_names(mass_variable)
        for hn in plot_cfg.histograms:
            hc = hist_map.get(hn)
            if hc:
                branches |= extract_branch_names(hc.variable)

        # Load MC events once for all eps2 values
        raw = _load_sample_raw(sname, sc, None, branches, aliases, config.luminosity, ann_scorer)
        total_scale = raw["total_scale"]

        # Apply display region selection to signal MC events
        rmask = Region(display_region_cfg).apply(raw["data"])
        if sc.selection:
            rmask &= np.asarray(safe_evaluate(sc.selection, raw["data"]), dtype=bool)

        if not np.any(rmask):
            logger.warning("signal_overlay: '%s' has no events in display region '%s'.",
                           sname, display_region_name)
            continue

        # Pre-compute mass values for window integral (once)
        mass_r = None
        if mass_variable:
            mass_r = np.asarray(safe_evaluate(mass_variable, raw["data"], mask=rmask), dtype=float)

        # Pre-load histogram variables (once per histogram, not per eps2)
        hist_vars = {}
        for hn in plot_cfg.histograms:
            hc = hist_map.get(hn)
            if hc:
                hist_vars[hn] = np.asarray(
                    safe_evaluate(hc.variable, raw["data"], mask=rmask), dtype=float)

        # Branches needed for lifetime weight
        z_r  = np.asarray(safe_evaluate(es.z_branch,         raw["data"], mask=rmask), dtype=float)
        bg_r = np.asarray(safe_evaluate(es.betagamma_branch, raw["data"], mask=rmask), dtype=float)
        bw_r = np.asarray(safe_evaluate(es.base_weight,      raw["data"], mask=rmask), dtype=float)

        for ci, eps2 in enumerate(eps2_list):
            # Lifetime weights
            ctau_mm = 8.109e-8 / (eps2 * ap_mass_mev)
            dz = z_r - es.target_z_mm
            L  = bg_r * ctau_mm
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                w = np.where((dz >= 0) & (L > 0),
                             bw_r * es.gen_length_mm * np.exp(-dz / L) / L,
                             0.0) * total_scale
            w = np.where(np.isfinite(w) & (w >= 0), w, 0.0)

            # n_signal from JSON
            json_entry = _find_json_entry(norm_data["signal"], sname, eps2, ap_mass=sc.ap_mass)
            if json_entry is None:
                logger.warning(
                    "signal_overlay: no JSON entry for '%s' eps2=%.3g — skipping.", sname, eps2)
                continue
            n_signal = _get_n_signal(json_entry, mass_show, display_region_name, meta)

            # Scale factor: signal integral in mass window → n_signal
            if mass_r is not None and n_signal > 0:
                win_mask = (mass_r >= mass_show - json_hw) & (mass_r <= mass_show + json_hw)
                win_integral = float(np.sum(w[win_mask]))
                scale = n_signal / win_integral if win_integral > 0 else 0.0
            elif n_signal > 0:
                total_w = float(np.sum(w))
                scale = n_signal / total_w if total_w > 0 else 0.0
            else:
                scale = 0.0

            logger.info(
                "signal_overlay: '%s' eps2=%.3g at m=%.3f GeV: n_signal=%.4g (scale=%.3g)",
                sname, eps2, mass_show, n_signal, scale,
            )

            # Fill histograms at this eps2
            hists = {}
            for hn, var_r in hist_vars.items():
                hc = hist_map[hn]
                hdata = fill_histogram(var_r, w, hc.bins, hc.x_min, hc.x_max)
                hists[hn] = hdata * scale

            # Create virtual SampleConfig with eps2-specific label and color
            vname = f"{sname}__eps2_{ci}"
            color = _EPS2_COLORS[ci % len(_EPS2_COLORS)]
            eps2_label = _format_eps2(eps2)
            if len(signal_names) > 1:
                label = f"{sc.label}, {eps2_label}"
            else:
                label = eps2_label

            vcfg = SampleConfig(name=vname, label=label, color=color, sample_type="signal")
            virtual_entries[vname] = {"sample_cfg": vcfg, "hists": hists}
            virtual_order.append(vname)

    # ---- generate one plot per histogram ----------------------------------
    mod_samples_map = dict(samples_map)
    for vname, vdata in virtual_entries.items():
        mod_samples_map[vname] = vdata["sample_cfg"]

    mod_plot_cfg = copy.copy(plot_cfg)
    mod_plot_cfg.samples = non_signal_names + virtual_order
    mod_plot_cfg.signal_samples = list(virtual_order)

    for hist_name in plot_cfg.histograms:
        hcfg = hist_map.get(hist_name)
        if hcfg is None:
            logger.warning("signal_overlay: histogram '%s' not found — skipping.", hist_name)
            continue

        # Shallow-copy region results (data + BG MC intact)
        mod_results = {}
        for rn, rd in (results or {}).items():
            mod_results[rn] = dict(rd)

        # Inject all virtual signal histograms under the display region
        for vname, vdata in virtual_entries.items():
            hdata = vdata["hists"].get(hist_name)
            if hdata is not None:
                mod_results.setdefault(display_region_name, {})[vname] = {hist_name: hdata}

        plot_stack(
            mod_plot_cfg, hcfg, display_region_cfg, mod_results,
            mod_samples_map, outdir, config.output_format,
            run_label=config.run_label,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_eps2(eps2):
    """Return a LaTeX string like $\\varepsilon^2 = 10^{-8}$."""
    exp = int(math.floor(math.log10(eps2) + 0.5))
    mantissa = eps2 / 10 ** exp
    if abs(mantissa - 1.0) < 0.05:
        return rf"$\varepsilon^2 = 10^{{{exp}}}$"
    return rf"$\varepsilon^2 = {mantissa:.1f}\times 10^{{{exp}}}$"


def _find_json_entry(signal_dict, sample_name, eps2, ap_mass=None):
    """Return the JSON signal entry for (sample_name, eps2).

    Matching priority:
    1. Exact label match (sample_name + known suffix patterns)
    2. Any entry whose label starts with sample_name and eps2 is close
    3. Any entry whose ap_mass matches and eps2 is close
       (handles analytic/MC split: ap_120 normalizes ap_120_mc)
    """
    # 1. Exact label match
    for suffix in (
        f"_ap_eps2_{eps2:.3e}",
        f"_ap_analytic_eps2_{eps2:.3e}",
        f"_simp_analytic_eps2_{eps2:.3e}",
    ):
        candidate = sample_name + suffix
        if candidate in signal_dict:
            return signal_dict[candidate]

    # 2. Proximity search among entries sharing the sample name prefix
    best_entry, best_diff = None, float("inf")
    for label, entry in signal_dict.items():
        if not label.startswith(sample_name + "_"):
            continue
        e2 = entry.get("eps2", float("nan"))
        diff = abs(e2 - eps2) / max(abs(eps2), 1e-30)
        if diff < best_diff:
            best_diff = diff
            best_entry = entry
    if best_diff < 1e-3:
        return best_entry

    # 3. ap_mass + eps2 fallback (e.g. ap_120_mc → ap_120 analytic entry)
    if ap_mass is not None:
        for label, entry in signal_dict.items():
            stored_mass = entry.get("ap_mass")
            if stored_mass is None or abs(stored_mass - ap_mass) > 1e-5:
                continue
            e2 = entry.get("eps2", float("nan"))
            diff = abs(e2 - eps2) / max(abs(eps2), 1e-30)
            if diff < 1e-3:
                logger.debug(
                    "_find_json_entry: '%s' eps2=%.3g matched via ap_mass=%.4f → '%s'",
                    sample_name, eps2, ap_mass, label,
                )
                return entry

    return None


def _get_n_signal(json_entry, mass_show, region_name, meta):
    """Extract n_signal_expected for (mass_show, region_name) from a JSON entry."""
    per_mass = json_entry.get("per_mass_gev", {})
    if not per_mass:
        return 0.0

    mass_key = min(per_mass.keys(), key=lambda k: abs(float(k) - mass_show))
    mass_entry = per_mass[mass_key]

    regions_json = mass_entry.get("regions", {})
    if region_name in regions_json:
        v = regions_json[region_name].get("n_signal")
        if v is not None:
            return float(v)

    norm_region = meta.get("norm_region", "")
    if norm_region and norm_region in regions_json:
        v = regions_json[norm_region].get("n_signal")
        if v is not None:
            return float(v)

    return float(mass_entry.get("n_signal_expected", 0.0))
