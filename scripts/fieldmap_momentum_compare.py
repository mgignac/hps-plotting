#!/usr/bin/env python3
"""Compare FEE momentum scale & resolution vs tanLambda / phi0 between two
data reconstructions that differ only in the field map used.

This re-uses the existing `smearing` plot-type machinery (iterative per-slice
Gaussian fit + scale/resolution summary panels), but the inputs here are the
pre-made TH2D histograms produced by the GBL alignment job
(`trk_params/p_vs_{tanLambda,phi}_{top,bottom}`) rather than a per-track TTree.
So instead of running the config pipeline we build the `results` dict directly
and hand it to `plot_smearing`.

Two "samples" are compared in the data/mc slots:
  - v9      : the (incorrect) v9 field map            -> data_sample
  - model3  : v8dev4 model3 twL5 iter2 (correct map)  -> mc_sample

The top summary panel shows sigma(p) vs the slicing axis (resolution); the
scale panel shows mu(p)/E_beam vs the slicing axis (momentum scale).
"""

import glob
import sys
from pathlib import Path

import numpy as np
import uproot

# Make `src` importable when run from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.hpsplot.histogram import Histogram2DData
from src.hpsplot.config import (
    SampleConfig, RegionConfig, HistogramConfig, SmearingConfig, PlotConfig,
)
from src.hpsplot.plotting.smearing import plot_smearing

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RUN = int(sys.argv[1]) if len(sys.argv) > 1 else 14750
BEAM_ENERGY = 3.74  # GeV, 2021 run
OUTPUT_DIR = f"plots/fieldmap_compare_v9_v10dev_{RUN}"
OUTPUT_FORMAT = "pdf"

# Both reconstructions live in the same FieldMapsDebugging/EoP area and differ
# ONLY in the field map used, so this is a clean field-map-only comparison of
# the same run's events (matched statistics ~ same event set).
_EOP = "/sdf/data/hps/users/mgignac/output/alignment/FieldMapsDebugging/EoP"
DATASETS = {
    "v9": dict(
        label="v9 field maps",
        color="#d62728",  # red
        # many per-job files under the run dir -> summed
        glob=f"{_EOP}/HPS_Run2021Pass1_v9_14185/{RUN}/*/data_events_aliRecon_gblplots.root",
    ),
    "v10dev": dict(
        label="v10-dev field maps",
        color="#1f77b4",  # blue
        glob=f"{_EOP}/HPS_Run2021Pass1_v10-dev_14185/{RUN}/*/data_events_aliRecon_gblplots.root",
    ),
}

# Slicing definitions: (histogram base name in trk_params, crop window, n slices)
SLICINGS = {
    "p_vs_tanlambda": dict(root="p_vs_tanLambda", x_lo=-0.06, x_hi=0.06, n=12,
                           x_label=r"tan$\lambda$"),
    "p_vs_phi":       dict(root="p_vs_phi",       x_lo=-0.10, x_hi=0.20, n=15,
                           x_label=r"$\phi_0$"),
}

# Track-volume regions -> TH2D name suffix in the alignment ntuple.
VOLUMES = {"top": "top", "bot": "bottom"}


# ---------------------------------------------------------------------------
# TH2D loading / reshaping
# ---------------------------------------------------------------------------
def load_summed_th2(glob_pattern, key):
    """Sum a named TH2D over every file matching glob_pattern (Poisson errors)."""
    files = sorted(glob.glob(glob_pattern))
    if not files:
        raise FileNotFoundError(f"no files match {glob_pattern}")
    contents = None
    x_edges = y_edges = None
    for f in files:
        h = uproot.open(f)[key]
        vals = np.asarray(h.values(), dtype=float)
        if contents is None:
            contents = vals.copy()
            x_edges = np.asarray(h.axis(0).edges(), dtype=float)
            y_edges = np.asarray(h.axis(1).edges(), dtype=float)
        else:
            contents += vals
    return x_edges, y_edges, contents, len(files)


def rebin_crop_x(x_edges, y_edges, contents, x_lo, x_hi, n_slices):
    """Crop the x (slicing) axis to [x_lo, x_hi] and rebin it to n_slices bins.

    Native x binning is fine and uniform; each native x-bin is assigned to a
    target slice by its center. y (fitted) axis is untouched. Poisson errors.
    """
    new_x_edges = np.linspace(x_lo, x_hi, n_slices + 1)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    target = np.digitize(x_centers, new_x_edges) - 1  # -1 / n_slices => out of range
    n_y = contents.shape[1]
    new_c = np.zeros((n_slices, n_y))
    for i in range(n_slices):
        sel = target == i
        if np.any(sel):
            new_c[i] = contents[sel].sum(axis=0)
    return Histogram2DData(
        x_edges=new_x_edges,
        y_edges=y_edges,
        contents=new_c,
        errors=np.sqrt(new_c),  # unweighted data counts -> Poisson
    )


# ---------------------------------------------------------------------------
# Build config dataclasses (shared across all plots)
# ---------------------------------------------------------------------------
def build_samples():
    smap = {}
    for name, d in DATASETS.items():
        smap[name] = SampleConfig(
            name=name, label=d["label"], color=d["color"],
            sample_type="data",
            derive_smearing=False,   # no smearing-difference panel
            show_scale=True,         # both appear on the scale (mu/E_beam) panel
        )
    return smap


def build_smearing_cfg():
    return SmearingConfig(
        data_sample="v9",
        mc_sample="v10dev",
        smearing_type="relative",
        fit_range=[2.2, 5.2],   # GeV: FEE peak region
        sigma_range=1.5,
        scale_panel=True,       # show mu / E_beam vs slicing axis
        scale_reference=None,   # ratio mode -> mu / beam_energy, ref line at 1
    )


def main():
    outdir = Path(OUTPUT_DIR)
    outdir.mkdir(parents=True, exist_ok=True)

    samples_map = build_samples()
    smearing_cfg = build_smearing_cfg()

    # region name -> summed TH2D suffix, plus an "all" that merges top+bottom
    region_defs = list(VOLUMES.items()) + [("all", None)]

    for hist_name, sl in SLICINGS.items():
        hist_cfg = HistogramConfig(
            name=hist_name,
            variable=sl["x_label"],
            x_label=sl["x_label"],
            y_variable="p",
            y_label_2d=r"$p$ [GeV]",
        )

        # results[region][sample][hist] = Histogram2DData
        results = {}
        for region_name, suffix in region_defs:
            results[region_name] = {}
            for sample_name, d in DATASETS.items():
                if suffix is not None:
                    xe, ye, c, nf = load_summed_th2(
                        d["glob"], f"trk_params/{sl['root']}_{suffix}")
                    h2d = rebin_crop_x(xe, ye, c, sl["x_lo"], sl["x_hi"], sl["n"])
                else:
                    # "all" = top + bottom
                    parts = []
                    for suf in VOLUMES.values():
                        xe, ye, c, nf = load_summed_th2(
                            d["glob"], f"trk_params/{sl['root']}_{suf}")
                        parts.append(rebin_crop_x(xe, ye, c,
                                                  sl["x_lo"], sl["x_hi"], sl["n"]))
                    h2d = parts[0] + parts[1]
                results[region_name][sample_name] = {hist_name: h2d}
                print(f"  loaded {sample_name:7s} {region_name:4s} {hist_name}: "
                      f"{h2d.contents.sum():.0f} entries")

        for region_name, _ in region_defs:
            region_cfg = RegionConfig(name=region_name, selection="1",
                                      label=region_name)
            plot_cfg = PlotConfig(
                name=f"fieldmap_{hist_name}",
                plot_type="smearing",
                histograms=[hist_name],
                regions=[region_name],
                samples=list(DATASETS.keys()),
                smearing=smearing_cfg,
            )
            plot_smearing(
                plot_cfg, hist_cfg, region_cfg,
                results, samples_map, str(outdir),
                output_format=OUTPUT_FORMAT, beam_energy=BEAM_ENERGY,
            )

    print(f"\nDone. Plots in {outdir}/")


if __name__ == "__main__":
    main()
