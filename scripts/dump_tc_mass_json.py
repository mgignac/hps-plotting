#!/usr/bin/env python3
"""Dump the TC vertex-mass histograms (data, MC per sample and total, with and without the
data/MC mass correction) to JSON, with the data luminosity.

The correction is the polynomial chosen in the fit JSON written by fit_tc_mass_ratio.py,
applied per event to the MC weight: w -> w * sum_i c_i m^i (m in GeV).
MC is lumi-scaled: xsec * L / N_gen (summary.json), times the per-event "weight".
Errors are sqrt(N) for data and sqrt(sum w^2) for MC.
"""
import argparse
import glob
import json
import re
from datetime import date

import numpy as np
import uproot

BASE = "/sdf/data/hps/physics2021/preselection/pass6dev/v1"
LUMI_FILE = "/sdf/data/hps/physics2021/data/recon/pass5_v9/merged/merge-batch-1/lumi.txt"
MASS = "vertex./vertex.invM_"


def read_lumi(path):
    lumi = {}
    for line in open(path):
        f = line.split()
        if len(f) >= 5 and f[0].isdigit() and f[4] != "N/A":
            lumi[int(f[0])] = float(f[4])
    return lumi


def load(files, weight=False, psum_min=None):
    """Vertex masses (and per-event weights) of the preselection tree; optional psum > psum_min."""
    m, w = [], []
    for f in files:
        a = uproot.open(f)["preselection"].arrays(
            [MASS] + (["weight"] if weight else []) + (["psum"] if psum_min is not None else []), library="np")
        sel = a["psum"] > psum_min if psum_min is not None else np.ones(len(a[MASS]), bool)
        m.append(a[MASS][sel])
        w.append(a["weight"][sel] if weight else np.ones(sel.sum()))
    return np.concatenate(m), np.concatenate(w)


def hist(m, w, edges):
    h, _ = np.histogram(m, edges, weights=w)
    e2, _ = np.histogram(m, edges, weights=w ** 2)
    return h, np.sqrt(e2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", default="plots/prompt_tc_pass5/full1pc/mass_ratio_fit.json")
    ap.add_argument("--data-dir", default="data_1pc_tc")
    ap.add_argument("--mc", nargs="+", default=["tritrig_tc_smeared", "wab_tc_smeared"])
    ap.add_argument("--min", type=float, default=None, help="default: fit range")
    ap.add_argument("--max", type=float, default=None, help="default: fit range")
    ap.add_argument("--bin-width", type=float, default=0.004, help="[GeV]")
    ap.add_argument("--out", default="plots/prompt_tc_pass5/full1pc/tc_mass_data_mc.json")
    args = ap.parse_args()

    fit = json.load(open(args.fit))
    chosen = fit["fits"][fit["chosen_order"]]
    coeffs = np.array(chosen["coeffs"])
    lo = args.min if args.min is not None else fit["fit_range"][0]
    hi = args.max if args.max is not None else fit["fit_range"][1]
    nb = int(round((hi - lo) / args.bin_width))
    edges = np.linspace(lo, lo + nb * args.bin_width, nb + 1)

    lumi_by_run = read_lumi(LUMI_FILE)
    dfiles = sorted(glob.glob(f"{BASE}/{args.data_dir}/*.root"))
    runs = sorted({int(re.search(r"hps_0*(\d+)_", f).group(1)) for f in dfiles})
    missing = [r for r in runs if r not in lumi_by_run]
    if missing:
        raise SystemExit(f"no luminosity for runs {missing}")
    lumi = sum(lumi_by_run[r] for r in runs)

    dm, _ = load(dfiles)
    hd, _ = np.histogram(dm, edges)

    mc_out, tot_u, tot_c, tot_ue2, tot_ce2 = {}, 0, 0, 0, 0
    for s in args.mc:
        d = f"{BASE}/{s}"
        summ = json.load(open(f"{d}/summary.json"))["summary"]
        ngen = summ["total_input_files"] * summ["n_events_per_file"]
        scale = summ["cross_section"] * lumi / ngen
        m, w = load(sorted(glob.glob(f"{d}/*.root")), weight=True)
        w = w * scale
        corr = np.polynomial.polynomial.polyval(m, coeffs)
        hu, eu = hist(m, w, edges)
        hc, ec = hist(m, w * corr, edges)
        mc_out[s] = dict(directory=d, cross_section_pb=summ["cross_section"], n_generated=ngen,
                         lumi_scale=scale, uncorrected=hu.tolist(), uncorrected_err=eu.tolist(),
                         corrected=hc.tolist(), corrected_err=ec.tolist())
        tot_u, tot_c = tot_u + hu, tot_c + hc
        tot_ue2, tot_ce2 = tot_ue2 + eu ** 2, tot_ce2 + ec ** 2

    out = dict(
        description=("2021 3.74 GeV prompt (TargetConstrainedV0Vertices_KF) TC vertex mass, "
                     "pass5 preselection (config_prompt_2021_pass5.py; data with run-by-run momentum "
                     "scale, MC smeared without truth match), m_vtx in [min, max). MC = tritrig + WAB "
                     "(pass5_v9 14272 hitSmearKill), lumi-scaled; 'corrected' MC is multiplied per event "
                     "by the data/MC mass correction."),
        created=str(date.today()),
        variable=MASS, units="GeV",
        bin_edges=edges.tolist(),
        bin_centers=(0.5 * (edges[1:] + edges[:-1])).tolist(),
        luminosity_pb=lumi,
        luminosity_source=LUMI_FILE,
        data=dict(directory=f"{BASE}/{args.data_dir}", runs=runs,
                  run_luminosity_pb={str(r): lumi_by_run[r] for r in runs},
                  counts=hd.tolist(), counts_err=np.sqrt(hd).tolist(),
                  total=int(hd.sum())),
        correction=dict(form="data/MC = sum_i coeffs[i] * m^i, m in GeV", order=fit["chosen_order"],
                        coeffs=coeffs.tolist(), cov=chosen["cov"], fit_range=fit["fit_range"],
                        fit_chi2=chosen["chi2"], fit_ndf=chosen["ndf"], fit_file=args.fit,
                        shape_only=fit.get("shape_only", False)),
        mc=mc_out,
        mc_total=dict(uncorrected=tot_u.tolist(), uncorrected_err=np.sqrt(tot_ue2).tolist(),
                      corrected=tot_c.tolist(), corrected_err=np.sqrt(tot_ce2).tolist()),
    )
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"lumi {lumi:.5f} pb^-1 ({len(runs)} runs), {nb} bins [{edges[0]:.3f}, {edges[-1]:.3f}) GeV")
    print(f"data {hd.sum():.0f}  MC uncorrected {tot_u.sum():.0f}  MC corrected {tot_c.sum():.0f}"
          f"  data/MC corrected {hd.sum() / tot_c.sum():.4f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
