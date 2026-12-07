"""Run-dependent isL1L1 efficiency study (plot_type: l1l1_run_study).

The hit-layer efficiency of the innermost silicon layers degraded over the 2021
run range, so `isL1L1` has a run dependence in data that the MC does not
reproduce.  When the expected number of prompt A' particles is converted into a
signal yield, the isL1L1 efficiency is taken from MC (flat in run) — which
over-counts signal in late runs.

This module plots the expected prompt-A' signal yield vs run number under two
methods on one canvas (integrals printed in the legend):

  * Method A (MC efficiency): the data dN/dm is counted in the *baseline* region
    (no isL1L1) and the Eq. 4 yield is multiplied by a flat isL1L1 efficiency
    measured on the signal A' MC.
  * Method B (data-absorbed): the data dN/dm is counted in the *l1l1* region
    (baseline & isL1L1), baking the run-dependent data inefficiency into dN/dm;
    no MC efficiency is applied.

Per run, the Eq. 4 prefactor K = f_rad·(3π ε²)/(2α)·(m/δm) is common and
run-independent, so Method-B / Method-A = eff_data(run) / eff_MC — the clean
data-vs-MC isL1L1 efficiency trend (provided the two regions differ only by
the isL1L1 requirement).
"""

import copy
import json
import logging
from pathlib import Path

import numpy as np

from ..region import Region
from ..sample import Sample, compute_luminosity, enumerate_runs
from ..signal_scaling import sarah_prompt_yield
from ..utils import extract_branch_names, safe_evaluate
from ..plotting.run_trend import plot_l1l1_run_study

logger = logging.getLogger(__name__)


def _clean_weights(weights, n_events):
    """Return a finite, non-negative weight array of length *n_events*.

    Mirrors the weight hygiene in signal_scaling.compute_signal_scale_factor:
    scalar weights are broadcast, and non-finite / negative weights (e.g. from
    lifetime reweighting of upstream-decay events) are zeroed.
    """
    if np.ndim(weights) == 0:
        weights = np.full(n_events, float(weights))
    weights = np.asarray(weights, dtype=float)
    weights = np.where(np.isfinite(weights), weights, 0.0)
    weights = np.where(weights >= 0.0, weights, 0.0)
    return weights


def _compute_eff_mc(signal_cfg, baseline_region, l1l1_region, mass_variable,
                    ap_mass, hw, aliases, eps2=None):
    """Weighted isL1L1 efficiency on the signal MC.

    eff = Σw[baseline & isL1L1 & window] / Σw[baseline & window], where the
    window is |m − ap_mass| < hw.

    When the signal sample defines an ``eps2_scan`` block and *eps2* is given,
    the weights are the A' exponential lifetime weights at that ε² (reusing
    signal_norm._aprime_weights) — i.e. the efficiency for a prompt-ish A' of
    that coupling.  Otherwise the sample's own ``weight`` expression is used.
    The overall weight normalization cancels in the ratio.
    """
    sample = Sample(signal_cfg)
    eff_aliases = {**aliases, **signal_cfg.aliases}
    es = signal_cfg.eps2_scan

    needed = (
        extract_branch_names(mass_variable)
        | extract_branch_names(baseline_region.selection)
        | extract_branch_names(l1l1_region.selection)
        | extract_branch_names(signal_cfg.weight)
    )
    if signal_cfg.selection:
        needed |= extract_branch_names(signal_cfg.selection)
    if es is not None and eps2:
        needed |= extract_branch_names(es.z_branch)
        needed |= extract_branch_names(es.betagamma_branch)
        needed |= extract_branch_names(es.base_weight)

    arrays = sample.load(list(needed), aliases=eff_aliases)

    base_mask = baseline_region.apply(arrays)
    l1l1_mask = l1l1_region.apply(arrays)
    if signal_cfg.selection:
        sel = np.asarray(safe_evaluate(signal_cfg.selection, arrays), dtype=bool)
        base_mask = base_mask & sel
        l1l1_mask = l1l1_mask & sel

    mass = np.asarray(safe_evaluate(mass_variable, arrays), dtype=float)
    window = np.abs(mass - ap_mass) < hw

    if es is not None and eps2:
        from .signal_norm import _aprime_weights
        ap_mass_mev = ap_mass * 1000.0
        ctau_mm = 8.109e-8 / (eps2 * ap_mass_mev) if ap_mass_mev > 0 else float("inf")
        z_arr  = np.asarray(safe_evaluate(es.z_branch, arrays), dtype=float)
        bg_arr = np.asarray(safe_evaluate(es.betagamma_branch, arrays), dtype=float)
        bw_arr = np.asarray(safe_evaluate(es.base_weight, arrays), dtype=float)
        # total_scale=1.0: a constant prefactor that cancels in numer/denom.
        weights = _aprime_weights(z_arr, bg_arr, bw_arr, ctau_mm,
                                  es.gen_length_mm, es.target_z_mm, 1.0)
        logger.info(
            "isL1L1 efficiency: lifetime-reweighted A' MC to ε²=%.3g "
            "(cτ=%.4g mm, gen_length=%.1f mm, target_z=%.2f mm)",
            eps2, ctau_mm, es.gen_length_mm, es.target_z_mm,
        )
    else:
        weights = _clean_weights(safe_evaluate(signal_cfg.weight, arrays), len(mass))

    denom = float(np.sum(weights[base_mask & window]))
    numer = float(np.sum(weights[l1l1_mask & window]))

    if denom <= 0.0:
        logger.warning(
            "isL1L1 efficiency: signal MC '%s' has zero baseline yield in "
            "[%.4f, %.4f] GeV — eff_MC = 0.",
            signal_cfg.name, ap_mass - hw, ap_mass + hw,
        )
        return 0.0

    eff = numer / denom
    logger.info(
        "isL1L1 efficiency (signal MC '%s'): %.4g / %.4g = %.4f "
        "(window [%.4f, %.4f] GeV)",
        signal_cfg.name, numer, denom, eff, ap_mass - hw, ap_mass + hw,
    )
    return eff


def _count_two_regions(data_cfg, baseline_region, l1l1_region, mass_variable,
                       ap_mass, hw, aliases):
    """Load one run's data once and count events in the mass window under both regions.

    Returns ``(n_base, n_l1l1)`` — raw data counts (weight = 1) in
    ``|m − ap_mass| < hw`` passing the baseline and l1l1 region selections
    respectively (plus any per-sample data selection).
    """
    sample = Sample(data_cfg)
    eff_aliases = {**aliases, **data_cfg.aliases}

    needed = (
        extract_branch_names(mass_variable)
        | extract_branch_names(baseline_region.selection)
        | extract_branch_names(l1l1_region.selection)
    )
    if data_cfg.selection:
        needed |= extract_branch_names(data_cfg.selection)

    arrays = sample.load(list(needed), aliases=eff_aliases)

    base_mask = baseline_region.apply(arrays)
    l1l1_mask = l1l1_region.apply(arrays)
    if data_cfg.selection:
        sel = np.asarray(safe_evaluate(data_cfg.selection, arrays), dtype=bool)
        base_mask = base_mask & sel
        l1l1_mask = l1l1_mask & sel

    mass = np.asarray(safe_evaluate(mass_variable, arrays), dtype=float)
    window = np.abs(mass - ap_mass) < hw

    n_base = float(np.sum(base_mask & window))
    n_l1l1 = float(np.sum(l1l1_mask & window))
    return n_base, n_l1l1


def run_l1l1_run_study(plot_cfg, config, samples_map, region_map, outdir,
                       ann_scorer=None):
    """Execute the run-dependent isL1L1 efficiency study for one plot."""
    cfg = plot_cfg.l1l1_run_study
    if cfg is None:
        logger.error("Plot '%s' is l1l1_run_study but has no l1l1_run_study config.",
                     plot_cfg.name)
        return

    # ---- resolve samples & regions ------------------------------------------
    data_name = cfg.data_sample or plot_cfg.data_sample
    if not data_name:
        data_name = next((n for n, s in samples_map.items()
                          if s.sample_type == "data"), None)
    if not data_name or data_name not in samples_map:
        logger.error("l1l1_run_study '%s': no data sample resolved.", plot_cfg.name)
        return
    data_cfg = samples_map[data_name]

    if cfg.signal_sample not in samples_map:
        logger.error("l1l1_run_study '%s': signal_sample '%s' not found.",
                     plot_cfg.name, cfg.signal_sample)
        return
    signal_cfg = samples_map[cfg.signal_sample]

    if cfg.baseline_region not in region_map or cfg.l1l1_region not in region_map:
        logger.error("l1l1_run_study '%s': baseline_region '%s' or l1l1_region "
                     "'%s' not found.", plot_cfg.name,
                     cfg.baseline_region, cfg.l1l1_region)
        return
    baseline_region = Region(region_map[cfg.baseline_region])
    l1l1_region = Region(region_map[cfg.l1l1_region])

    hw = cfg.mass_window_half_width
    ap_mass = cfg.ap_mass
    delta_m = 2.0 * hw
    eps2 = cfg.eps2

    # ---- radiative fraction (float or expression in m [GeV]) ----------------
    rad_frac_spec = cfg.rad_frac if cfg.rad_frac is not None else config.scaling_rad_frac
    if isinstance(rad_frac_spec, str):
        rad_frac = float(safe_evaluate(rad_frac_spec, {"m": np.array([ap_mass])}))
    else:
        rad_frac = float(rad_frac_spec)
    logger.info("l1l1_run_study '%s': m_A'=%.4f GeV, ε²=%.3g, δm=%.4f GeV, f_rad=%.4f",
                plot_cfg.name, ap_mass, eps2, delta_m, rad_frac)

    # ---- flat isL1L1 efficiency from signal MC ------------------------------
    # Lifetime-reweighted to cfg.eps2 when the signal sample has an eps2_scan block.
    eff_mc = _compute_eff_mc(signal_cfg, baseline_region, l1l1_region,
                             cfg.mass_variable, ap_mass, hw, config.aliases,
                             eps2=eps2)

    # ---- Method C correction: eff_signal / eff_radiative (both from MC) ------
    # dN/dm is dominated by radiative SM events, so Method B bakes in the data's
    # *radiative* isL1L1 efficiency.  Multiplying by eff_sig/eff_rad converts that
    # to the signal isL1L1 efficiency while keeping the run-dependent data
    # degradation.  Skipped gracefully if the radiative sample is unavailable.
    eff_rad = None
    correction = None
    if cfg.rad_sample:
        if cfg.rad_sample not in samples_map:
            logger.warning("l1l1_run_study '%s': rad_sample '%s' not found — "
                           "skipping Method C.", plot_cfg.name, cfg.rad_sample)
        else:
            try:
                # Radiative SM is prompt — no lifetime reweighting (eps2=None).
                eff_rad = _compute_eff_mc(samples_map[cfg.rad_sample],
                                          baseline_region, l1l1_region,
                                          cfg.mass_variable, ap_mass, hw,
                                          config.aliases, eps2=None)
            except Exception as e:
                logger.warning("l1l1_run_study '%s': could not compute radiative "
                               "efficiency (%s) — skipping Method C.", plot_cfg.name, e)
            if eff_rad and eff_rad > 0 and eff_mc > 0:
                correction = eff_mc / eff_rad
                logger.info("Method C correction = eff_sig/eff_rad = %.4f / %.4f = %.4f",
                            eff_mc, eff_rad, correction)
            elif eff_rad is not None:
                logger.warning("l1l1_run_study '%s': eff_rad=%.4g eff_sig=%.4g — "
                               "Method C disabled.", plot_cfg.name, eff_rad or 0.0, eff_mc)

    # ---- per-run data counts → Eq. 4 yields ---------------------------------
    runs = enumerate_runs(data_cfg.directories, data_cfg.run_min,
                          data_cfg.run_max, data_cfg.exclude_runs)
    logger.info("l1l1_run_study '%s': %d run(s) found.", plot_cfg.name, len(runs))

    records = []
    for run_label, fpaths in runs:
        run_data_cfg = copy.deepcopy(data_cfg)
        run_data_cfg.directory = list(fpaths)
        run_data_cfg.directories = list(fpaths)

        n_base, n_l1l1 = _count_two_regions(
            run_data_cfg, baseline_region, l1l1_region,
            cfg.mass_variable, ap_mass, hw, config.aliases,
        )

        yield_a = sarah_prompt_yield(ap_mass, eps2, n_base, delta_m, rad_frac) * eff_mc
        yield_b = sarah_prompt_yield(ap_mass, eps2, n_l1l1, delta_m, rad_frac)
        # Poisson errors propagated from the (raw) data counts.
        err_a = yield_a / np.sqrt(n_base) if n_base > 0 else 0.0
        err_b = yield_b / np.sqrt(n_l1l1) if n_l1l1 > 0 else 0.0

        lumi = 0.0
        if config.lumi_file:
            lumi = compute_luminosity(list(fpaths), config.lumi_file)

        logger.info("  run %s: N_base=%.0f N_l1l1=%.0f → A=%.4g B=%.4g (lumi=%.4g)",
                    run_label, n_base, n_l1l1, yield_a, yield_b, lumi)

        record = {
            "run_label": run_label,
            "n_base": n_base,
            "n_l1l1": n_l1l1,
            "yield_a": yield_a,
            "yield_b": yield_b,
            "err_a": err_a,
            "err_b": err_b,
            "lumi": lumi,
        }
        if correction is not None:
            record["yield_c"] = yield_b * correction
            record["err_c"] = err_b * correction
        records.append(record)

    if not records:
        logger.warning("l1l1_run_study '%s': no runs produced records — skipping plot.",
                       plot_cfg.name)
        return

    meta = {
        "ap_mass": ap_mass,
        "eps2": eps2,
        "delta_m": delta_m,
        "rad_frac": rad_frac,
        "eff_mc": eff_mc,
        "eff_rad": eff_rad,
        "correction": correction,
        "baseline_region": cfg.baseline_region,
        "l1l1_region": cfg.l1l1_region,
        "signal_sample": cfg.signal_sample,
        "rad_sample": cfg.rad_sample,
        "data_sample": data_name,
        "integral_a": float(np.sum([r["yield_a"] for r in records])),
        "integral_b": float(np.sum([r["yield_b"] for r in records])),
    }
    if correction is not None:
        meta["integral_c"] = float(np.sum([r["yield_c"] for r in records]))
    logger.info("l1l1_run_study '%s': ∫A=%.4g (MC eff), ∫B=%.4g (data isL1L1), "
                "∫B/∫A=%.4f",
                plot_cfg.name, meta["integral_a"], meta["integral_b"],
                meta["integral_b"] / meta["integral_a"] if meta["integral_a"] else float("nan"))
    if correction is not None:
        logger.info("l1l1_run_study '%s': ∫C=%.4g (corrected), ∫C/∫A=%.4f",
                    plot_cfg.name, meta["integral_c"],
                    meta["integral_c"] / meta["integral_a"] if meta["integral_a"] else float("nan"))

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / cfg.output_json
    with open(json_path, "w") as f:
        json.dump({"meta": meta, "runs": records}, f, indent=2)
    logger.info("Saved: %s", json_path)

    plot_l1l1_run_study(records, cfg, meta, outdir,
                        config.output_format, plot_cfg.name)
