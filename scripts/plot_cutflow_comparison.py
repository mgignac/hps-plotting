#!/usr/bin/env python3
"""
Compare two cutflow histograms from directories of ROOT files.

Loops over all .root files in each input path, sums vertex_cutflow_h (or
another histogram via --hist), and plots both cutflows superimposed.

Usage:
    python scripts/plot_cutflow_comparison.py PATH1 PATH2 [options]

    python scripts/plot_cutflow_comparison.py \\
        /path/to/ap120MeV /path/to/simp120MeV \\
        --label1 "A' 120 MeV" --label2 "SIMP 120 MeV" \\
        -o plots/cutflow_120.pdf
"""

import argparse
import glob
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import uproot


# ── ROOT label → matplotlib ────────────────────────────────────────────────────

def root_label_to_mpl(label):
    """Convert ROOT/TLatex label to matplotlib math string."""
    s = label
    # Replace ROOT #symbol with LaTeX \symbol
    s = re.sub(r"#([A-Za-z]+)", r"\\\1", s)
    # Wrap in math mode
    return f"${s}$"


# ── histogram loading ──────────────────────────────────────────────────────────

def load_cutflow(path, hist_name):
    """Sum hist_name over all .root files in path. Returns (values, labels)."""
    files = sorted(glob.glob(os.path.join(path, "*.root")))
    if not files:
        sys.exit(f"No .root files found in: {path}")

    total = None
    labels = None

    for fpath in files:
        with uproot.open(fpath) as f:
            if hist_name not in f:
                continue
            h = f[hist_name]
            vals = h.values()
            if total is None:
                total = vals.copy()
                labels = h.axes[0].labels()
            else:
                total += vals

    if total is None:
        sys.exit(f"Histogram '{hist_name}' not found in any file under: {path}")

    return total, labels


# ── plotting ───────────────────────────────────────────────────────────────────

def make_plot(vals1, vals2, labels, label1, label2, output, normalize):
    mpl_labels = [root_label_to_mpl(l) for l in labels]
    n = len(labels)
    xs = np.arange(n)

    if normalize:
        v1 = vals1 / vals1[0]
        v2 = vals2 / vals2[0]
        ylabel_abs = "Cumulative efficiency"
    else:
        v1 = vals1.astype(float)
        v2 = vals2.astype(float)
        ylabel_abs = "Events"

    if normalize:
        fig, ax_top = plt.subplots(figsize=(max(10, n * 0.9), 6))
    else:
        fig, axes = plt.subplots(2, 1, figsize=(max(10, n * 0.9), 8),
                                 gridspec_kw={"height_ratios": [3, 1]},
                                 sharex=True)
        ax_top, ax_ratio = axes

    # — top panel —
    kw = dict(linestyle="-", linewidth=1, markersize=7)
    ax_top.plot(xs, v1, marker="o", color="steelblue", label=label1, **kw)
    ax_top.plot(xs, v2, marker="s", color="darkorange", label=label2, **kw)

    ax_top.set_ylabel(ylabel_abs)
    if normalize:
        ax_top.set_ylim(0, 1.05)
    else:
        ax_top.set_yscale("log")
        ax_top.set_ylim(bottom=max(0.5, min(v1.min(), v2.min()) * 0.5))
    ax_top.legend(fontsize=10)
    ax_top.grid(axis="y", linestyle="--", alpha=0.4)
    ax_top.set_title("Cutflow comparison")
    ax_top.set_xticks(xs)
    ax_top.set_xticklabels(mpl_labels, rotation=45, ha="right", fontsize=9)
    ax_top.set_xlim(-0.6, n - 0.4)

    if not normalize:
        # — ratio panel: v2 / v1 —
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(v1 > 0, v2 / v1, np.nan)

        ax_ratio.plot(xs, ratio, marker="o", color="gray", linestyle="-", linewidth=1, markersize=5)
        ax_ratio.axhline(1.0, color="black", linewidth=0.8, linestyle="--")
        ax_ratio.set_ylabel(f"{label2} / {label1}", fontsize=9)
        ax_ratio.set_ylim(0, max(2.0, np.nanmax(ratio) * 1.2))
        ax_ratio.grid(axis="y", linestyle="--", alpha=0.4)
        ax_ratio.set_xticks(xs)
        ax_ratio.set_xticklabels(mpl_labels, rotation=45, ha="right", fontsize=9)
        ax_ratio.set_xlim(-0.6, n - 0.4)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}")


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Compare two cutflow histograms from directories of ROOT files."
    )
    parser.add_argument("path1", help="First input directory (*.root files)")
    parser.add_argument("path2", help="Second input directory (*.root files)")
    parser.add_argument("--label1", default=None,
                        help="Legend label for path1 (default: directory name)")
    parser.add_argument("--label2", default=None,
                        help="Legend label for path2 (default: directory name)")
    parser.add_argument("--hist", default="vertex_cutflow_h",
                        help="Histogram name (default: vertex_cutflow_h)")
    parser.add_argument("-o", "--output", default="cutflow_comparison.pdf",
                        help="Output file (default: cutflow_comparison.pdf)")
    parser.add_argument("--normalize", action="store_true",
                        help="Normalize both cutflows to their first bin")
    args = parser.parse_args()

    label1 = args.label1 or os.path.basename(args.path1.rstrip("/"))
    label2 = args.label2 or os.path.basename(args.path2.rstrip("/"))

    print(f"Loading {args.hist} from {args.path1} ...")
    vals1, labels = load_cutflow(args.path1, args.hist)
    print(f"Loading {args.hist} from {args.path2} ...")
    vals2, _ = load_cutflow(args.path2, args.hist)

    if len(vals1) != len(vals2):
        sys.exit(f"Histograms have different numbers of bins: {len(vals1)} vs {len(vals2)}")

    print(f"\n{'Cut':<50} {label1:>15} {label2:>15}")
    print("-" * 82)
    for i, lbl in enumerate(labels):
        print(f"{lbl:<50} {vals1[i]:>15.0f} {vals2[i]:>15.0f}")

    make_plot(vals1, vals2, labels, label1, label2, args.output, args.normalize)


if __name__ == "__main__":
    main()
