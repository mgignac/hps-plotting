"""Integrated yield vs run number plots for --per-file pipeline."""

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

from .style import add_hps_label

logger = logging.getLogger(__name__)


def plot_run_trend(plot_cfg, run_records, region_name, samples_map, output_dir, output_format="pdf"):
    """Plot integrated event yields vs run number with a data/MC ratio panel.

    Parameters
    ----------
    plot_cfg : PlotConfig
        The run_trend plot configuration.
    run_records : list of (run_label, dict, float)
        Each entry is ``(run_label, {sample_name: yield}, lumi)``,
        one per run in the order they were processed.
    region_name : str
        Name of the region these yields correspond to.
    samples_map : dict
        Mapping sample_name → SampleConfig.
    output_dir : str
    output_format : str
    """
    if not run_records:
        logger.warning("No run data collected for run_trend plot '%s' / '%s'", plot_cfg.name, region_name)
        return

    run_labels = np.array([r[0] for r in run_records])
    yield_dicts = [r[1] for r in run_records]
    lumis = np.array([r[2] for r in run_records])

    data_name = plot_cfg.data_sample
    bg_names = []
    for s_name in plot_cfg.samples:
        if s_name == data_name:
            continue
        s_cfg = samples_map.get(s_name)
        if s_cfg and s_cfg.sample_type == "background":
            bg_names.append(s_name)

    n_runs = len(run_labels)

    # Sequential bin positions — every run gets its own labeled bin.
    x_pos = np.arange(n_runs)
    bar_width = 0.8
    x_label = "Run number"
    # Font size for run-number tick labels: shrink for large run counts
    tick_fontsize = max(2, min(7, int(400 / max(n_runs, 1))))

    # Collect yields; normalise to events / pb^-1 where lumi > 0
    lumi_safe = np.where(lumis > 0, lumis, np.nan)
    data_yields_raw = np.array([d.get(data_name, 0.0) for d in yield_dicts])
    data_yields = data_yields_raw / lumi_safe
    bg_by_sample_raw = {s: np.array([d.get(s, 0.0) for d in yield_dicts]) for s in bg_names}
    bg_by_sample = {s: bg_by_sample_raw[s] / lumi_safe for s in bg_names}
    mc_total = np.zeros(n_runs)
    for s in bg_names:
        mc_total += np.nan_to_num(bg_by_sample[s])

    has_data = bool(data_name) and np.any(np.nan_to_num(data_yields) > 0)
    has_mc = np.any(mc_total > 0)
    has_ratio = has_data and has_mc

    fig_width = 12
    if has_ratio:
        fig = plt.figure(figsize=(fig_width, 8))
        gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.05)
        ax_main = fig.add_subplot(gs[0])
        ax_ratio = fig.add_subplot(gs[1], sharex=ax_main)
    else:
        fig, ax_main = plt.subplots(figsize=(fig_width, 6))
        ax_ratio = None

    # Stacked MC bars
    if has_mc and bg_names:
        bottom = np.zeros(n_runs)
        for s_name in bg_names:
            heights = bg_by_sample[s_name]
            s_cfg = samples_map.get(s_name)
            ax_main.bar(
                x_pos, heights, bottom=bottom,
                label=f"{s_cfg.label} ({np.nansum(bg_by_sample_raw[s_name]):.0f} total)" if s_cfg else s_name,
                color=s_cfg.color if s_cfg else None,
                alpha=0.7,
                width=bar_width,
            )
            bottom += heights

    # Data points with Poisson error bars (sqrt(N_raw) / lumi)
    if has_data:
        data_err = np.sqrt(np.maximum(data_yields_raw, 1.0)) / lumi_safe
        s_cfg = samples_map.get(data_name)
        ax_main.errorbar(
            x_pos, data_yields, yerr=data_err,
            fmt="o",
            color=s_cfg.color if s_cfg else "black",
            label=f"{s_cfg.label} ({np.sum(data_yields_raw):.0f} total)" if s_cfg else f"Data ({np.sum(data_yields_raw):.0f} total)",
            markersize=5,
            linewidth=1.2,
            zorder=5,
        )

    ax_main.set_ylabel(r"Events / pb$^{-1}$")
    ax_main.legend(loc="upper right")
    add_hps_label(ax_main)

    def _apply_run_ticks(ax, visible=True):
        ax.set_xticks(x_pos)
        ax.set_xticklabels(run_labels, rotation=90, ha="center", fontsize=tick_fontsize,
                           visible=visible)

    if not has_ratio:
        ax_main.set_xlabel(x_label)
        _apply_run_ticks(ax_main)

    # Ratio panel
    if has_ratio and ax_ratio is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(mc_total > 0, np.nan_to_num(data_yields) / mc_total, np.nan)
            ratio_err = np.where(mc_total > 0, data_err / mc_total, np.nan)

        ax_ratio.errorbar(
            x_pos, ratio, yerr=ratio_err,
            fmt="o", color="black", markersize=4, linewidth=1.2,
        )
        ax_ratio.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
        ax_ratio.set_ylabel("Data / MC")
        ax_ratio.set_ylim(plot_cfg.ratio_y_min, plot_cfg.ratio_y_max)
        ax_ratio.set_xlabel(x_label)
        _apply_run_ticks(ax_ratio)
        # Hide labels on top canvas after setting them on the shared x-axis
        plt.setp(ax_main.get_xticklabels(), visible=False)

    # Save plot
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = f"{plot_cfg.name}_{region_name}"
    outpath = outdir / f"{stem}.{output_format}"
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved: %s", outpath)

    # Write JSON summary: one entry per run
    json_data = {}
    for i, run_label in enumerate(run_labels):
        entry = {
            "lumi": float(lumis[i]),
            "data": float(data_yields[i]),
            "mc_total": float(mc_total[i]),
            "backgrounds": {s: float(bg_by_sample[s][i]) for s in bg_names},
        }
        if has_ratio and mc_total[i] > 0:
            entry["data_mc_ratio"] = float(data_yields[i] / mc_total[i])
        json_data[run_label] = entry

    json_path = outdir / f"{stem}.json"
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2)
    logger.info("Saved: %s", json_path)


def plot_l1l1_run_study(records, cfg, meta, output_dir, output_format, plot_name):
    """Plot the data dN/dm vs run number for up to three methods.

    Method A = baseline dN/dm (no isL1L1) × flat MC isL1L1 efficiency.
    Method B = data dN/dm with isL1L1 applied.
    Method C = Method B × (eff_sig / eff_rad) — only when ``meta["correction"]`` is
    set (a radiative-SM sample was available); it corrects Method B's
    radiative-population efficiency to the signal efficiency.

    All are dN/dm = N / δm in the mass window, optionally divided by per-run
    luminosity (``cfg.per_lumi``).  When ``cfg.show_ratio`` is set, a lower panel
    shows B/A and (if present) C/A per run — C/A being the clean data-vs-MC
    radiative isL1L1 efficiency (degradation) factor.  The y-axis autoscales unless
    ratio_y_min/max are given.  Run-number labels appear only on the bottom panel.
    The JSON summary is written by the caller.
    """
    if not records:
        logger.warning("No run records for l1l1_run_study plot '%s'", plot_name)
        return

    run_labels = np.array([r["run_label"] for r in records])
    n_base = np.array([r["n_base"] for r in records], dtype=float)
    n_l1l1 = np.array([r["n_l1l1"] for r in records], dtype=float)
    lumi = np.array([r["lumi"] for r in records], dtype=float)

    eff_mc = meta["eff_mc"]
    delta_m = meta["delta_m"]

    # dN/dm = N / δm [events / GeV], optionally per pb^-1.
    per_lumi = getattr(cfg, "per_lumi", True) and bool(np.any(lumi > 0))
    lumi_safe = np.where(lumi > 0, lumi, np.nan)
    dndm_base = n_base / delta_m
    dndm_l1l1 = n_l1l1 / delta_m
    if per_lumi:
        dndm_base = dndm_base / lumi_safe
        dndm_l1l1 = dndm_l1l1 / lumi_safe

    a = dndm_base * eff_mc   # Method A: baseline dN/dm × MC isL1L1 efficiency
    b = dndm_l1l1            # Method B: dN/dm with isL1L1
    with np.errstate(divide="ignore", invalid="ignore"):
        err_a = np.where(n_base > 0, a / np.sqrt(n_base), 0.0)
        err_b = np.where(n_l1l1 > 0, b / np.sqrt(n_l1l1), 0.0)

    # Method C: Method B × (eff_sig / eff_rad).  None when no radiative sample.
    correction = meta.get("correction")
    c = b * correction if correction else None
    err_c = err_b * correction if correction else None

    n_runs = len(run_labels)
    x_pos = np.arange(n_runs)
    x_label = "Run number"
    tick_fontsize = max(2, min(7, int(400 / max(n_runs, 1))))
    ylabel = r"$dN/dm$ [events / GeV" + (r" / pb$^{-1}$]" if per_lumi else "]")

    show_ratio = getattr(cfg, "show_ratio", True)

    fig_width = 14
    if show_ratio:
        fig = plt.figure(figsize=(fig_width, 8))
        gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.05)
        ax_main = fig.add_subplot(gs[0])
        ax_ratio = fig.add_subplot(gs[1], sharex=ax_main)
    else:
        fig, ax_main = plt.subplots(figsize=(fig_width, 6))
        ax_ratio = None

    ax_main.errorbar(
        x_pos, a, yerr=err_a, fmt="o",
        color="#c44e52", markersize=5, linewidth=1.2, zorder=5,
        label=f"Method A: baseline dN/dm $\\times$ MC isL1L1 eff (= {eff_mc:.3f})",
    )
    ax_main.errorbar(
        x_pos, b, yerr=err_b, fmt="s",
        color="#4c72b0", markersize=5, linewidth=1.2, zorder=6,
        label="Method B: data dN/dm with isL1L1",
    )
    if c is not None:
        ax_main.errorbar(
            x_pos, c, yerr=err_c, fmt="^",
            color="#55a868", markersize=5, linewidth=1.2, zorder=7,
            label=f"Method C: B $\\times$ eff$_{{sig}}$/eff$_{{rad}}$ (= {correction:.3f})",
        )

    ax_main.set_ylabel(ylabel)
    ax_main.set_ylim(bottom=0)
    ax_main.set_xlim(-0.5, n_runs - 0.5)
    ax_main.legend(loc="upper right")
    add_hps_label(ax_main)

    if show_ratio and ax_ratio is not None:
        # No run-number labels on the main panel; only the ratio panel shows them.
        ax_main.tick_params(axis="x", labelbottom=False)

        with np.errstate(divide="ignore", invalid="ignore"):
            rel_a = np.where(n_base > 0, 1.0 / np.sqrt(n_base), 0.0)
            rel_b = np.where(n_l1l1 > 0, 1.0 / np.sqrt(n_l1l1), 0.0)
            ratio_ab = np.where(a > 0, b / a, np.nan)
            ratio_ab_err = np.abs(ratio_ab) * np.sqrt(rel_a ** 2 + rel_b ** 2)
            # C/A = (data rad eff) / (MC rad eff): the clean degradation factor.
            ratio_ca = np.where(a > 0, c / a, np.nan) if c is not None else None
            ratio_ca_err = (np.abs(ratio_ca) * np.sqrt(rel_a ** 2 + rel_b ** 2)
                            if ratio_ca is not None else None)

        ax_ratio.errorbar(
            x_pos, ratio_ab, yerr=ratio_ab_err,
            fmt="s", color="#4c72b0", markersize=4, linewidth=1.2, label="B / A",
        )
        if ratio_ca is not None:
            ax_ratio.errorbar(
                x_pos, ratio_ca, yerr=ratio_ca_err,
                fmt="^", color="#55a868", markersize=4, linewidth=1.2, label="C / A",
            )
            ax_ratio.legend(loc="upper right", fontsize=8, ncol=2)
        ax_ratio.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
        ax_ratio.set_ylabel("ratio to A")

        # Autoscale to the data (keeping 1.0 in view) unless limits are given.
        if cfg.ratio_y_min is not None or cfg.ratio_y_max is not None:
            ax_ratio.set_ylim(cfg.ratio_y_min, cfg.ratio_y_max)
        else:
            stack = ratio_ab if ratio_ca is None else np.concatenate([ratio_ab, ratio_ca])
            finite = stack[np.isfinite(stack)]
            if finite.size:
                lo = min(0.95, float(finite.min()) * 0.9)
                hi = max(1.05, float(finite.max()) * 1.1)
                ax_ratio.set_ylim(max(0.0, lo), hi)

        ax_ratio.set_xlabel(x_label)
        ax_ratio.set_xlim(-0.5, n_runs - 0.5)
        ax_ratio.set_xticks(x_pos)
        ax_ratio.set_xticklabels(run_labels, rotation=90, ha="center",
                                 fontsize=tick_fontsize)
    else:
        ax_main.set_xlabel(x_label)
        ax_main.set_xticks(x_pos)
        ax_main.set_xticklabels(run_labels, rotation=90, ha="center",
                                fontsize=tick_fontsize)

    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    outpath = outdir / f"{plot_name}.{output_format}"
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved: %s", outpath)
