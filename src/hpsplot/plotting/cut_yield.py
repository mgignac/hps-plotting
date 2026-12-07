"""Cut-integrated yield plots.

For each bin position i, the y-value is the integral of the histogram
from bin i to the last bin (right-facing cut) or from the first bin to
bin i (left-facing cut).  The x-value is the bin center, so the plot
reads as "events passing cut at x" vs x.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .style import add_hps_label

logger = logging.getLogger(__name__)


def _cumulative(hdata, direction):
    """Return (x_centers, y_cumulative, y_errors) for the given direction."""
    contents = hdata.bin_contents
    errors = hdata.bin_errors
    centers = hdata.bin_centers

    if direction == "right":
        # integral from bin i to last bin
        y = np.cumsum(contents[::-1])[::-1]
        e = np.sqrt(np.cumsum((errors[::-1]) ** 2))[::-1]
    else:
        # integral from first bin to bin i
        y = np.cumsum(contents)
        e = np.sqrt(np.cumsum(errors ** 2))

    return centers, y, e


def plot_cut_yield(plot_cfg, hist_cfg, region_cfg, results, samples_map, output_dir,
                   output_format="pdf", run_label=""):
    """Create a cut-integrated yield plot.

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
    cut_cfg = plot_cfg.cut_yield
    direction = cut_cfg.direction if cut_cfg is not None else "right"
    normalize = plot_cfg.normalize

    region_name = region_cfg.name
    hist_name = hist_cfg.name
    region_results = results.get(region_name, {})

    fig, ax = plt.subplots(figsize=(8, 6))

    for s_name in plot_cfg.samples:
        hdata = region_results.get(s_name, {}).get(hist_name)
        if hdata is None:
            continue

        s_cfg = samples_map[s_name]
        hplot = hdata.normalized() if normalize else hdata
        centers, y, e = _cumulative(hplot, direction)

        ax.step(centers, y, where="mid", color=s_cfg.color, label=s_cfg.label, linewidth=1.5)
        ax.fill_between(centers, y - e, y + e, step="mid", color=s_cfg.color, alpha=0.15)

    arrow = r"$\rightarrow$" if direction == "right" else r"$\leftarrow$"
    cut_label = f"Integrated yield ({arrow} cut)"
    ax.set_ylabel("Normalized" if normalize else cut_label)
    ax.set_xlabel(hist_cfg.x_label if hist_cfg.x_label else hist_cfg.variable)

    if hist_cfg.log_y:
        ax.set_yscale("log")
        yvals_pos = [y_val for line in ax.lines for y_val in line.get_ydata()
                     if np.isfinite(y_val) and y_val > 0]
        if yvals_pos:
            bottom = max(min(yvals_pos) / 10.0, 1e-4)
            top = max(yvals_pos) * (hist_cfg.y_top_scale if hist_cfg.y_top_scale != 1.0 else 5.0)
            ax.set_ylim(bottom=bottom, top=top)
    else:
        ax.set_ylim(bottom=0)
        if hist_cfg.y_top_scale != 1.0:
            ax.set_ylim(top=ax.get_ylim()[1] * hist_cfg.y_top_scale)

    ax.legend(loc="upper right" if direction == "right" else "upper left")
    add_hps_label(ax, run_label=run_label)

    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    fname = f"{plot_cfg.name}_{region_name}_{hist_name}.{output_format}"
    outpath = outdir / fname
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved: %s", outpath)
