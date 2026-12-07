"""Tail-map plot: 2D density of peak-normalized momentum (p / p_peak) versus an
arbitrary quantity, for studying where the radiative low-momentum tail comes from.

The y axis is p divided by the per-sample fitted Gaussian peak (data-derived, so
it cannot be written as an expression). Each x-column is optionally normalized to
unit area, turning the map into the conditional density P(p/p_peak | x) so the
tail (p/p_peak < 1) is comparable across x regardless of how many tracks land in
each column. A per-column median + 16/84% quantile profile is overlaid.
"""

import logging
import re as _re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from .style import add_hps_label
from ..region import Region
from ..utils import safe_evaluate, extract_branch_names

logger = logging.getLogger(__name__)


def plot_tail_map(plot_cfg, region_cfg, config, samples_map, output_dir, output_format):
    """Render one tail-map figure for a single sample in one region."""
    from .abcd import _load_sample_raw          # lazy: shared raw loader
    from ..results import _fitted_peak          # lazy: avoids import cycle

    tm = plot_cfg.tail_map
    if tm is None:
        logger.warning("plot_type=tail_map but no 'tail_map:' block for plot '%s'", plot_cfg.name)
        return

    region = Region(region_cfg)
    region_name = region_cfg.name
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    sample_name = tm.sample or (plot_cfg.samples[0] if plot_cfg.samples else None)
    if sample_name is None or sample_name not in samples_map:
        logger.warning("tail_map: no valid sample for plot '%s' (sample=%r)", plot_cfg.name, sample_name)
        return
    cfg_s = samples_map[sample_name]

    effective_aliases = {**config.aliases, **cfg_s.aliases}
    all_branches = (extract_branch_names(tm.x_variable)
                    | extract_branch_names(tm.p_variable)
                    | extract_branch_names(region_cfg.selection))
    raw = _load_sample_raw(sample_name, cfg_s, None, all_branches,
                           effective_aliases, config.luminosity)
    data = raw["data"]

    mask = region.apply(data)
    if cfg_s.selection:
        mask = mask & np.asarray(safe_evaluate(cfg_s.selection, data), dtype=bool)

    x = np.asarray(safe_evaluate(tm.x_variable, data, mask=mask), dtype=float)
    p = np.asarray(safe_evaluate(tm.p_variable, data, mask=mask), dtype=float)
    finite = np.isfinite(x) & np.isfinite(p)
    x, p = x[finite], p[finite]
    if len(x) == 0:
        logger.warning("tail_map: no events for %s / %s, skipping.", plot_cfg.name, region_name)
        return

    # Peak-normalize momentum by the fitted Gaussian peak of this sample/region.
    peak = _fitted_peak(p)
    if not (peak > 0):
        logger.warning("tail_map: non-positive fitted peak (%.4g) for %s / %s, skipping.",
                       peak, plot_cfg.name, region_name)
        return
    y = p / peak

    # x range
    x_lo = tm.x_min if tm.x_min is not None else float(np.percentile(x, 0.5))
    x_hi = tm.x_max if tm.x_max is not None else float(np.percentile(x, 99.5))
    if not (x_hi > x_lo):
        x_hi = x_lo + 1.0

    counts, x_edges, y_edges = np.histogram2d(
        x, y, bins=[tm.x_bins, tm.y_bins],
        range=[[x_lo, x_hi], [tm.y_min, tm.y_max]],
    )
    disp = counts.T.copy()  # shape (n_y, n_x): rows = y, cols = x

    # Blank low-statistics columns so column-normalization doesn't turn a handful
    # of tracks (e.g. the tanLambda~0 top/bottom acceptance gap) into bright cells.
    col_total = disp.sum(axis=0)
    low_stat = col_total < tm.min_column_entries

    if tm.column_normalize:
        col_sum = col_total[np.newaxis, :]
        disp = np.divide(disp, col_sum, out=np.zeros_like(disp), where=col_sum > 0)
        cb_label = "fraction / column"
    else:
        cb_label = "events / bin"

    disp[:, low_stat] = np.nan  # NaN cells render transparent in pcolormesh

    # Color scale
    if tm.log_color:
        positive = disp[np.isfinite(disp) & (disp > 0)]
        vmin = float(positive.min()) if positive.size else 1e-6
        vmax = float(positive.max()) if positive.size else 1.0
        norm = mpl.colors.LogNorm(vmin=vmin, vmax=vmax)
    else:
        norm = None

    fig, ax = plt.subplots(figsize=(9, 6))
    pcm = ax.pcolormesh(x_edges, y_edges, disp, cmap=tm.cmap, norm=norm)
    cb = fig.colorbar(pcm, ax=ax, pad=0.02)
    cb.set_label(cb_label)

    # Reference line at the peak (p / p_peak = 1)
    ax.axhline(1.0, color="white", linestyle=":", linewidth=1.0, alpha=0.8)

    # Per-column median + 16/84% quantile profile from the raw y values
    if tm.profile:
        x_idx = np.digitize(x, x_edges) - 1  # 0..n_x-1 for in-range
        centers = 0.5 * (x_edges[:-1] + x_edges[1:])
        # Full-length arrays with NaN where a column is too sparse, so the line
        # breaks across blanked gaps instead of interpolating over them.
        med = np.full(tm.x_bins, np.nan)
        q16 = np.full(tm.x_bins, np.nan)
        q84 = np.full(tm.x_bins, np.nan)
        for b in range(tm.x_bins):
            sel = x_idx == b
            if int(np.sum(sel)) >= max(tm.min_column_entries, 20):
                yb = y[sel]
                med[b] = np.median(yb)
                q16[b] = np.percentile(yb, 16)
                q84[b] = np.percentile(yb, 84)
        if np.any(np.isfinite(med)):
            ax.plot(centers, med, color="red", linewidth=1.8, label="median")
            ax.plot(centers, q16, color="red", linewidth=1.0, linestyle="--", label="16 / 84%")
            ax.plot(centers, q84, color="red", linewidth=1.0, linestyle="--")
            ax.legend(loc="lower right", fontsize=9, framealpha=0.7)

    ax.set_xlabel(tm.x_label)
    ax.set_ylabel(tm.y_label)
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(tm.y_min, tm.y_max)
    add_hps_label(ax, lumi=config.luminosity,
                  extra_lines=[f"{samples_map[sample_name].label}  |  {region_cfg.label}",
                               f"$p_{{\\rm peak}}$ = {peak:.4g}"],
                  run_label=config.run_label)
    fig.tight_layout()

    plot_clean = _re.sub(r"[^a-zA-Z0-9]", "_", plot_cfg.name).strip("_")
    reg_clean = _re.sub(r"[^a-zA-Z0-9]", "_", region_name).strip("_")
    outfile = outdir / f"tail_map_{plot_clean}_{reg_clean}.{output_format}"
    fig.savefig(outfile)
    plt.close(fig)
    logger.info("tail_map [%s / %s]: %d events, p_peak=%.4g -> %s",
                plot_cfg.name, region_name, len(x), peak, outfile.name)
