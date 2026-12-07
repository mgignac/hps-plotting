#!/usr/bin/env python3
r"""Format injection-scan JSON files into LaTeX tables for the technical note.

Usage
-----
  python scripts/injection_scan_latex.py \
      plots/pseudo_exp_80/injection_scan.json  \
      plots/pseudo_exp_120/injection_scan.json \
      plots/pseudo_exp_180/injection_scan.json \
      [--regions L1L1 L1L2 L2L2] \
      [--output injection_tables.tex]

Output
------
One \begin{table}...\end{table} block per (mass point × region), each with
a row for every sigma value in the scan.  All tables are written to the output
file (or stdout if --output is omitted).

Columns per table
-----------------
  Injection   - target injection strength in σ units
  Scale       - MC scale factor applied
  N_sig^A     - injected signal events in region A
  N_sig^BCD   - total injected signal in control regions B+C+D (leakage)
  N_A^obs     - observed events in region A (data + signal)
  N_bkg       - ABCD background estimate ± stat. error
  Bias (%)    - (N_bkg_est - N_bkg_baseline) / N_bkg_baseline × 100
  Pull        - (N_A^obs - N_bkg) / sqrt(N_bkg)
"""

import argparse
import json
import math
import sys
from pathlib import Path


def fmt(v, decimals=2):
    """Format a float, suppressing trailing zeros."""
    return f"{v:.{decimals}f}"


def fmt_pm(val, err, decimals=1):
    """Format 'val +/- err' for use inside LaTeX math mode ($...$)."""
    return rf"{val:.{decimals}f} \pm {err:.{decimals}f}"


def build_table(mass_GeV, region_name, region_label, baseline, scan_rows):
    """Return a list of lines forming one LaTeX table."""
    mass_MeV = round(mass_GeV * 1000)
    N_bkg_base = baseline["N_bkg"]
    N_bkg_base_err = baseline["N_bkg_err"]
    hw  = baseline["mass_window_half_width_GeV"] * 1000   # → MeV
    gap = baseline["sideband_gap_GeV"] * 1000
    sw  = baseline["sideband_width_GeV"] * 1000

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(
        rf"\caption{{Signal injection scan for the {region_label} region "
        rf"at $m_{{A'}} = {mass_MeV}$\,MeV\@. "
        rf"Baseline ABCD estimate: $N_{{\rm bkg}}^0 = {fmt_pm(N_bkg_base, N_bkg_base_err)}$. "
        rf"Mass window: $\pm{hw:.2f}$\,MeV; "
        rf"sideband gap/width: {gap:.2f}/{sw:.2f}\,MeV.}}"
    )
    lines.append(
        rf"\label{{tab:inj_scan_{mass_MeV}_{region_name}}}"
    )
    lines.append(r"\begin{tabular}{cccccccc}")
    lines.append(r"\hline\hline")
    lines.append(
        r"$n_\sigma$ & Scale & $N_{\rm sig}^A$ & $N_{\rm sig}^{BCD}$ & "
        r"$N_A^{\rm obs}$ & $N_{\rm bkg}^{\rm ABCD}$ & Bias (\%) & Pull \\"
    )
    lines.append(r"\hline")

    for row in scan_rows:
        nsig    = row["inject_nsig"]
        scale   = row["scale_factor"]
        nsig_A  = row["N_sig_A"]
        nsig_BCD = row["N_sig_B"] + row["N_sig_C"] + row["N_sig_D"]
        nA_obs  = row["N_A_obs"]
        nbkg    = row["N_bkg_est"]
        nbkg_err = row["N_bkg_est_err"]
        bias_pct = row["bkg_bias_frac"] * 100.0
        pull    = row["pull"]

        lines.append(
            rf"${nsig:.0f}$ & "
            rf"${scale:.4f}$ & "
            rf"${nsig_A:.1f}$ & "
            rf"${nsig_BCD:.1f}$ & "
            rf"${nA_obs:.1f}$ & "
            rf"${fmt_pm(nbkg, nbkg_err)}$ & "
            rf"${bias_pct:+.1f}$ & "
            rf"${pull:.2f}$ \\"
        )

    lines.append(r"\hline\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    lines.append("")
    return lines


def build_combined_table(mass_GeV, region_names, region_labels, baselines, scans):
    """One table showing all regions side-by-side for a given mass point.

    Columns: sigma | (N_sig_A, N_bkg, Bias%, Pull) × n_regions
    """
    mass_MeV = round(mass_GeV * 1000)
    n_reg = len(region_names)
    col_spec = "c" + "|cccc" * n_reg

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(
        rf"\caption{{Signal injection scan at $m_{{A'}} = {mass_MeV}$\,MeV "
        rf"for all track-layer regions. "
        rf"For each region the baseline ABCD background estimate $N_{{\rm bkg}}^0$ "
        rf"is: "
        + ", ".join(
            rf"{lbl}: {baselines[rn]['N_bkg']:.1f}"
            for rn, lbl in zip(region_names, region_labels)
        )
        + r".}"
    )
    lines.append(rf"\label{{tab:inj_scan_{mass_MeV}_combined}}")
    lines.append(rf"\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\hline\hline")

    # Header row 1 — region names spanning 4 cols each
    header1 = r"$n_\sigma$ & " + " & ".join(
        rf"\multicolumn{{4}}{{c}}{{{lbl}}}" for lbl in region_labels
    ) + r" \\"
    lines.append(header1)

    # Header row 2 — column labels
    sub = r"$N_{\rm sig}^A$ & $N_{\rm bkg}$ & Bias\,(\%) & Pull"
    header2 = r" & " + " & ".join([sub] * n_reg) + r" \\"
    lines.append(header2)
    lines.append(r"\hline")

    # Data rows — zip over the scan lists (assumed same length / same sigma values)
    for idx, row0 in enumerate(scans[region_names[0]]):
        nsig = row0["inject_nsig"]
        parts = [rf"${nsig:.0f}$"]
        for rn in region_names:
            row = scans[rn][idx]
            parts.append(rf"${row['N_sig_A']:.1f}$")
            parts.append(
                rf"${row['N_bkg_est']:.1f} \pm {row['N_bkg_est_err']:.1f}$"
            )
            parts.append(rf"${row['bkg_bias_frac']*100:+.1f}$")
            parts.append(rf"${row['pull']:.2f}$")
        lines.append(" & ".join(parts) + r" \\")

    lines.append(r"\hline\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    lines.append("")
    return lines


def process_file(json_path, regions_filter):
    """Read one injection-scan JSON and return (lines, mass_GeV)."""
    with open(json_path) as f:
        data = json.load(f)

    meta    = data["meta"]
    regions = data["regions"]
    mass_GeV = meta["ap_mass_GeV"]
    mass_MeV = round(mass_GeV * 1000)

    region_names = [r for r in regions if (not regions_filter or r in regions_filter)]
    if not region_names:
        print(f"WARNING: no matching regions in {json_path}", file=sys.stderr)
        return [], mass_GeV

    region_labels = {
        "inclusive": "Inclusive",
        "L1L1": "L1L1",
        "L1L2": "L1L2",
        "L2L2": "L2L2",
    }

    all_lines = []

    # --- Per-region tables ---
    all_lines.append(f"% === m_A' = {mass_MeV} MeV — per-region tables ===")
    for rn in region_names:
        rdata    = regions[rn]
        baseline = rdata["baseline"]
        scan     = rdata["scan"]
        rlabel   = region_labels.get(rn, rn)
        all_lines += build_table(mass_GeV, rn, rlabel, baseline, scan)

    # --- Combined table (all regions in one row) ---
    # Only include regions that appear in all available data
    combined_names = [r for r in region_names if r in regions]
    if len(combined_names) > 1:
        all_lines.append(f"% === m_A' = {mass_MeV} MeV — combined table ===")
        all_lines += build_combined_table(
            mass_GeV,
            combined_names,
            [region_labels.get(r, r) for r in combined_names],
            {r: regions[r]["baseline"] for r in combined_names},
            {r: regions[r]["scan"]     for r in combined_names},
        )

    return all_lines, mass_GeV


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("json_files", nargs="+",
                        help="Injection scan JSON files (one per mass point)")
    parser.add_argument("--regions", nargs="*", default=None,
                        help="Only include these regions (default: all)")
    parser.add_argument("--output", "-o", default=None,
                        help="Output .tex file; omit to write to stdout")
    parser.add_argument("--combined-only", action="store_true",
                        help="Write only the combined (all-region) table, skip per-region tables")
    args = parser.parse_args()

    regions_filter = set(args.regions) if args.regions else None

    output_lines = [
        r"% Auto-generated by scripts/injection_scan_latex.py",
        r"% Columns: inject_nsig | scale | N_sig_A | N_sig_BCD | N_A_obs | N_bkg±err | bias(%) | pull",
        "",
    ]

    # Sort input files by ap_mass so tables appear in ascending mass order
    def _mass_key(jf):
        try:
            with open(jf) as f:
                return json.load(f)["meta"]["ap_mass_GeV"]
        except Exception:
            return 0.0

    for jf in sorted(args.json_files, key=_mass_key):
        lines, mass_GeV = process_file(jf, regions_filter)
        if args.combined_only:
            # Keep only lines after the per-region tables (combined section)
            try:
                combined_start = next(
                    i for i, ln in enumerate(lines)
                    if "combined table" in ln
                )
                lines = lines[combined_start:]
            except StopIteration:
                pass
        output_lines += lines

    text = "\n".join(output_lines) + "\n"

    if args.output:
        Path(args.output).write_text(text)
        print(f"Wrote {args.output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
