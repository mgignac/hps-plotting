"""Normalized shape comparison overlay plots."""

import json
import logging
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from ..histogram import HistogramData
from .fit import DISPLAY_PARAMS, fit_histogram
from .style import add_hps_label

logger = logging.getLogger(__name__)


# Distinct colors for region overlays (used when regions, not samples, are compared)
_REGION_OVERLAY_COLORS = [
    "#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#17becf",
]


def plot_region_overlay(plot_cfg, hist_cfg, region_cfgs, results, samples_map,
                        output_dir, output_format, run_label=None):
    """Overlay the same histogram drawn from several *regions* (single sample).

    Unlike ``plot_overlay`` (which overlays samples within one region and writes
    one file per region), this overlays one curve per region on a single axes,
    each normalized to unit area when ``plot_cfg.normalize`` is set. One file is
    written per histogram.

    The sample is taken from ``plot_cfg.data_sample`` if set, else the first
    entry of ``plot_cfg.samples``.
    """
    hist_name = hist_cfg.name
    sample_name = plot_cfg.data_sample or (plot_cfg.samples[0] if plot_cfg.samples else None)
    if sample_name is None:
        logger.warning("region_overlay '%s': no sample specified, skipping.", plot_cfg.name)
        return

    # Collect the histogram for each region that has data, preserving config order.
    drawn = []  # list of (region_cfg, color, hdata_raw)
    for i, region_cfg in enumerate(region_cfgs):
        hdata = results.get(region_cfg.name, {}).get(sample_name, {}).get(hist_name)
        if hdata is None:
            continue
        color = _REGION_OVERLAY_COLORS[i % len(_REGION_OVERLAY_COLORS)]
        drawn.append((region_cfg, color, hdata))

    if not drawn:
        logger.warning("region_overlay '%s' / %s: no regions had data, skipping.",
                       plot_cfg.name, hist_name)
        return

    # A ratio inset is drawn when requested and exactly two regions are overlaid:
    # the absolute (unnormalized) ratio of the second region over the first.
    has_ratio = plot_cfg.show_ratio and len(drawn) == 2

    if has_ratio:
        fig = plt.figure(figsize=(8, 8))
        gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.05)
        ax = fig.add_subplot(gs[0])
        ax_ratio = fig.add_subplot(gs[1], sharex=ax)
    else:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax_ratio = None

    for region_cfg, color, hdata in drawn:
        hplot = hdata.normalized() if plot_cfg.normalize else hdata
        n_entries = int(round(hdata.bin_contents.sum()))
        label = f"{region_cfg.label} ({n_entries})"
        ax.step(hplot.bin_centers, hplot.bin_contents, where="mid",
                color=color, label=label, linewidth=1.5)
        ax.fill_between(
            hplot.bin_centers,
            hplot.bin_contents - hplot.bin_errors,
            hplot.bin_contents + hplot.bin_errors,
            step="mid", color=color, alpha=0.15,
        )

    if hist_cfg.log_y:
        ax.set_yscale("log")
    ax.set_ylabel("Normalized to 1" if plot_cfg.normalize else "Entries")
    legend_title = samples_map[sample_name].label if sample_name in samples_map else sample_name
    ax.legend(title=legend_title)
    add_hps_label(ax, run_label=run_label)

    if ax_ratio is not None:
        (denom_cfg, _, denom_hdata) = drawn[0]
        (numer_cfg, _, numer_hdata) = drawn[1]
        # Ratio follows the top panel: when shapes are normalized, divide the
        # normalized shapes (ratio hovers near 1); otherwise divide raw counts.
        if plot_cfg.normalize:
            denom_hdata = denom_hdata.normalized()
            numer_hdata = numer_hdata.normalized()
        denom = denom_hdata.bin_contents
        numer = numer_hdata.bin_contents
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(denom > 0, numer / denom, np.nan)
            # Independent Poisson errors on numerator and denominator counts.
            ratio_err = np.where(
                (denom > 0) & (numer > 0),
                np.abs(ratio) * np.sqrt(
                    (numer_hdata.bin_errors / np.where(numer > 0, numer, 1)) ** 2
                    + (denom_hdata.bin_errors / denom) ** 2
                ),
                np.nan,
            )
        ax_ratio.errorbar(
            denom_hdata.bin_centers, ratio, yerr=ratio_err,
            fmt="o", color="black", markersize=4, linewidth=1.0,
        )
        ax_ratio.set_ylabel(f"{numer_cfg.label} / {denom_cfg.label}")
        ax_ratio.set_xlabel(hist_cfg.x_label if hist_cfg.x_label else hist_cfg.variable)
        if plot_cfg.ratio_y_min is not None and plot_cfg.ratio_y_max is not None:
            ax_ratio.set_ylim(plot_cfg.ratio_y_min, plot_cfg.ratio_y_max)
        ax_ratio.grid(axis="y", linestyle=":", alpha=0.5)
        plt.setp(ax.get_xticklabels(), visible=False)
    else:
        ax.set_xlabel(hist_cfg.x_label if hist_cfg.x_label else hist_cfg.variable)

    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    outpath = outdir / f"{plot_cfg.name}_{hist_name}.{output_format}"
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved: %s", outpath)


def _shift_histogram(hdata, shift):
    """Return hdata translated by -shift along x, rebinned onto the same edges.

    Contents (and squared errors) are redistributed by linear interpolation of
    the cumulative sum, i.e. assuming a flat distribution within each bin.
    """
    edges = hdata.bin_edges

    def moved(values):
        cum = np.concatenate([[0.0], np.cumsum(values)])
        return np.diff(np.interp(edges + shift, edges, cum))

    return HistogramData(
        bin_edges=edges.copy(),
        bin_contents=moved(hdata.bin_contents),
        bin_errors=np.sqrt(np.clip(moved(hdata.bin_errors ** 2), 0.0, None)),
    )


def _update_fit_json(path, key, records):
    """Merge fit results for one plot/region/histogram into a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if path.exists():
        with open(path) as f:
            data = json.load(f)
    data[key] = records
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    logger.info("Updated fit results: %s [%s]", path, key)


def plot_overlay(plot_cfg, hist_cfg, region_cfg, results, samples_map, output_dir,
                 output_format="pdf", run_label=""):
    """Create an overlay plot comparing histogram shapes across samples.

    When plot_cfg.data_sample is set, the data sample is drawn as black markers
    and a Data/MC ratio panel is added below the main panel.

    Parameters
    ----------
    plot_cfg : PlotConfig
    hist_cfg : HistogramConfig
    region_cfg : RegionConfig
    results : dict
        results[region_name][sample_name][hist_name] → HistogramData
    samples_map : dict
        sample_name → SampleConfig
    output_dir : str
    output_format : str
    """
    region_name = region_cfg.name
    hist_name = hist_cfg.name
    normalize = plot_cfg.normalize
    data_name = plot_cfg.data_sample

    region_results = results.get(region_name, {})

    # Fits are done on the unshifted histograms. With fit.center, each fitted
    # sample is then shifted so its fitted mean sits at zero; the reported
    # parameters stay those of the unshifted fit.
    fit_results = {}
    if plot_cfg.fit is not None:
        fit_cfg = plot_cfg.fit
        for fit_sample in fit_cfg.samples or plot_cfg.samples[:1]:
            hdata = region_results.get(fit_sample, {}).get(hist_name)
            if hdata is None:
                continue
            result = fit_histogram(hdata.normalized() if normalize else hdata, fit_cfg, hist_cfg)
            if result is not None:
                fit_results[fit_sample] = result
        if fit_cfg.center:
            region_results = {s: dict(h) for s, h in region_results.items()}
            for fit_sample, (popt, _, _, _, labels) in fit_results.items():
                if r"\mu" in labels:
                    mu = popt[labels.index(r"\mu")]
                    region_results[fit_sample][hist_name] = _shift_histogram(
                        region_results[fit_sample][hist_name], mu)

    # Determine if we draw a ratio panel
    has_ratio = bool(data_name) and data_name in region_results and plot_cfg.show_ratio

    if has_ratio:
        fig = plt.figure(figsize=(8, 8))
        gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.05)
        ax = fig.add_subplot(gs[0])
        ax_ratio = fig.add_subplot(gs[1], sharex=ax)
    else:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax_ratio = None

    # Collect normalized data histogram for ratio
    data_hdata_norm = None
    if has_ratio:
        raw = region_results.get(data_name, {}).get(hist_name)
        if raw is not None:
            data_hdata_norm = raw.normalized() if normalize else raw

    mc_samples = [s for s in plot_cfg.samples if s != data_name]

    # Draw signal lines before data so data markers sit on top (zorder=5),
    # then reorder legend handles to put data first.
    _draw_order = mc_samples + ([data_name] if data_name else [])
    for s_name in _draw_order:
        hdata = region_results.get(s_name, {}).get(hist_name)
        if hdata is None:
            continue

        s_cfg = samples_map[s_name]
        label = s_cfg.label
        hplot = hdata.normalized() if normalize else hdata
        bin_centers = hplot.bin_centers

        is_data = s_name == data_name
        if is_data:
            ax.errorbar(
                bin_centers, hplot.bin_contents,
                yerr=hplot.bin_errors,
                fmt="o", color=s_cfg.color,
                label=label,
                markersize=4, linewidth=1.0,
                zorder=5,
            )
        else:
            ax.step(
                bin_centers, hplot.bin_contents,
                where="mid",
                color=s_cfg.color,
                label=label,
                linewidth=1.5,
            )
            ax.fill_between(
                bin_centers,
                hplot.bin_contents - hplot.bin_errors,
                hplot.bin_contents + hplot.bin_errors,
                step="mid",
                color=s_cfg.color,
                alpha=0.15,
            )

        # Ratio panel
        if ax_ratio is not None and not is_data and data_hdata_norm is not None:
            hmc_norm = hdata.normalized() if normalize else hdata
            denom = hmc_norm.bin_contents
            numer = data_hdata_norm.bin_contents
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(denom > 0, numer / denom, np.nan)
                ratio_err = np.where(
                    denom > 0,
                    data_hdata_norm.bin_errors / denom,
                    np.nan,
                )
            ax_ratio.errorbar(
                bin_centers, ratio,
                yerr=ratio_err,
                fmt="o", color=s_cfg.color,
                markersize=4, linewidth=1.0,
            )

    ax.set_ylabel("Normalized" if normalize else (hist_cfg.y_label if hist_cfg.y_label else "Events"))

    if hist_cfg.log_y:
        ax.set_yscale("log")
        # Derive range from all plotted line data; fill_between polygons with near-zero
        # lower bounds confuse matplotlib's log-scale autoscale badly.
        yvals_pos = [y for line in ax.lines for y in line.get_ydata()
                     if np.isfinite(y) and y > 0]
        if yvals_pos:
            raw_bottom = min(yvals_pos)
            raw_top = max(yvals_pos)
            floor = 1e-4 if normalize else 1e-4
            bottom = max(raw_bottom / 10.0, floor)
            top = raw_top * (hist_cfg.y_top_scale if hist_cfg.y_top_scale != 1.0 else 5.0)
        else:
            bottom = 1e-4 if normalize else 1e-3
            top = 1.0
        ax.set_ylim(bottom=bottom, top=top)
    else:
        ax.set_ylim(bottom=0)
        if hist_cfg.y_top_scale != 1.0:
            ax.set_ylim(top=ax.get_ylim()[1] * hist_cfg.y_top_scale)

    # Fit overlay
    if plot_cfg.fit is not None:
        fit_cfg = plot_cfg.fit
        fit_samples = fit_cfg.samples or plot_cfg.samples[:1]
        fit_records = {}
        # With several fitted samples, each fit takes its sample's color
        multi = len(fit_samples) > 1
        text_y = 0.80 if multi else 0.55
        shown = DISPLAY_PARAMS.get(fit_cfg.function)
        unit = f"\\ \\mathrm{{{fit_cfg.param_units}}}" if fit_cfg.param_units else ""
        for fit_sample in fit_samples:
            if fit_sample not in fit_results:
                continue
            popt, pcov, x_curve, y_curve, param_labels = fit_results[fit_sample]
            perr = np.sqrt(np.diag(pcov))
            if fit_cfg.center and r"\mu" in param_labels:
                x_curve = x_curve - popt[param_labels.index(r"\mu")]
            color = samples_map[fit_sample].color if multi else fit_cfg.color
            ax.plot(x_curve, y_curve, color=color, linewidth=2,
                    linestyle="--", label=None if multi else "Fit")
            if fit_cfg.show_params:
                lines = [samples_map[fit_sample].label] if multi else []
                for name, val, err in zip(param_labels, popt, perr):
                    if shown is not None and name not in shown:
                        continue
                    scale = 1.0 if name == "A" else fit_cfg.param_scale
                    vfmt = ".2f" if fit_cfg.param_units else ".3g"
                    lines.append(f"${name} = {val * scale:{vfmt}} \\pm "
                                 f"{err * scale:.2g}{unit}$")
                    logger.info("  fit %s / %s / %s: %s = %.6g +- %.2g %s",
                                fit_sample, region_name, hist_name, name,
                                val * scale, err * scale, fit_cfg.param_units)
                ax.text(0.95, text_y, "\n".join(lines),
                        transform=ax.transAxes, fontsize=10, color=color,
                        verticalalignment="top", horizontalalignment="right",
                        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
                text_y -= 0.05 * len(lines) + 0.03
            if fit_cfg.json_output:
                fit_records[fit_sample] = {
                    "directory": samples_map[fit_sample].directory,
                    "label": samples_map[fit_sample].label,
                    "units": fit_cfg.param_units,
                    "params": {
                        name.strip("\\"): {
                            "value": float(val * (1.0 if name == "A" else fit_cfg.param_scale)),
                            "error": float(err * (1.0 if name == "A" else fit_cfg.param_scale)),
                        }
                        for name, val, err in zip(param_labels, popt, perr)
                    },
                }
        if fit_cfg.json_output and fit_records:
            _update_fit_json(fit_cfg.json_output,
                             f"{plot_cfg.name}/{region_name}/{hist_name}", fit_records)

    handles, labels = ax.get_legend_handles_labels()
    if data_name and data_name in samples_map:
        data_label = samples_map[data_name].label
        if data_label in labels:
            i = labels.index(data_label)
            handles = [handles[i]] + handles[:i] + handles[i+1:]
            labels  = [labels[i]]  + labels[:i]  + labels[i+1:]
    ax.legend(handles, labels, loc="upper right")
    add_hps_label(ax, run_label=run_label)

    if ax_ratio is not None:
        ax_ratio.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
        ax_ratio.set_ylabel(plot_cfg.ratio_label)
        ax_ratio.set_xlabel(hist_cfg.x_label if hist_cfg.x_label else hist_cfg.variable)
        ax_ratio.set_ylim(plot_cfg.ratio_y_min, plot_cfg.ratio_y_max)
        plt.setp(ax.get_xticklabels(), visible=False)
    else:
        ax.set_xlabel(hist_cfg.x_label if hist_cfg.x_label else hist_cfg.variable)

    # Save
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    fname = f"{plot_cfg.name}_{region_name}_{hist_name}.{output_format}"
    outpath = outdir / fname
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved: %s", outpath)
