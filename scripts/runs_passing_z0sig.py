"""Tally which run numbers contribute events passing the z0sig selections.

The preselection ntuple has no run-number branch, so the run is parsed from the
filename (merged_hps_0RRRRR_jobN...root). Each data file is processed
independently; for every run we record total preselection events and events
passing each region, so the passing-event distribution can be compared against
the dataset's natural per-run statistics.

    python scripts/runs_passing_z0sig.py
"""
import glob
import re
from collections import defaultdict

import numpy as np
import uproot

DATA = "/sdf/data/hps/physics2021/preselection/v12/data_1pc"
TREE = "preselection"

B = {
    "isL1L1":       "isL1L1",
    "psum":         "psum",
    "vtx_proj_sig": "vtx_proj_sig",
    "min_y0":       "min_y0",
    "ele_y0err":    "ele_y0err",
    "pos_y0err":    "pos_y0err",
    "vertex_mass":  "vertex./vertex.invM_",
    "ele_y0":       "ele./ele.track_/ele.track_.z0_",
    "pos_y0":       "pos./pos.track_/pos.track_.z0_",
}

RUN_RE = re.compile(r"_hps_0*(\d+)_job")


def regions(d):
    base = (d["isL1L1"].astype(bool) & (d["psum"] > 3.0) & (d["vtx_proj_sig"] < 2.8))
    z0sig = (d["ele_y0"] * d["pos_y0"] /
             np.sqrt((d["pos_y0"] * d["ele_y0err"])**2 +
                     (d["ele_y0"] * d["pos_y0err"])**2))
    m60 = (d["vertex_mass"] > 0.055) & (d["vertex_mass"] < 0.065)
    m120 = (d["vertex_mass"] > 0.115) & (d["vertex_mass"] < 0.125)
    return {
        "60_z0sig":  base & (z0sig < -5.0) & m60,
        "120_z0sig": base & (z0sig < -5.0) & m120,
        "60_miny0":  base & (d["min_y0"] > 0.20) & m60,
        "120_miny0": base & (d["min_y0"] > 0.20) & m120,
    }


def main():
    files = sorted(glob.glob(f"{DATA}/*.root"))
    total = defaultdict(int)
    passed = {k: defaultdict(int) for k in ("60_z0sig", "120_z0sig", "60_miny0", "120_miny0")}

    for f in files:
        m = RUN_RE.search(f)
        run = int(m.group(1)) if m else -1
        with uproot.open(f"{f}:{TREE}") as t:
            arrs = t.arrays(list(B.values()), library="np")
        d = {k: np.asarray(arrs[v], dtype=float) for k, v in B.items()}
        total[run] += len(d["psum"])
        for rname, mask in regions(d).items():
            passed[rname][run] += int(np.sum(mask))

    runs = sorted(total)
    grand = sum(total.values())
    print(f"{len(runs)} runs, {grand} total preselection events\n")

    for rname in ("120_z0sig", "60_z0sig"):
        p = passed[rname]
        npass = sum(p.values())
        nruns_hit = sum(1 for r in runs if p[r] > 0)
        print("=" * 70)
        print(f"Region {rname}: {npass} passing events across {nruns_hit}/{len(runs)} runs")
        print(f"{'run':>8} {'pass':>5} {'total_evt':>11} {'pass/Mevt':>10} {'expect':>7} {'ratio':>6}")
        for r in sorted(runs, key=lambda x: -p[x]):
            if p[r] == 0:
                continue
            rate = 1e6 * p[r] / total[r]
            expect = npass * total[r] / grand          # uniform expectation
            ratio = p[r] / expect if expect > 0 else float("nan")
            print(f"{r:>8} {p[r]:>5} {total[r]:>11} {rate:>10.3f} {expect:>7.2f} {ratio:>6.2f}")
        # crude uniformity check: are passes consistent with Poisson around expectation?
        chi2 = sum((p[r] - npass * total[r] / grand)**2 / (npass * total[r] / grand)
                   for r in runs if total[r] > 0)
        print(f"  chi2 vs uniform (per-run, scaled by stats) = {chi2:.1f} "
              f"for {len(runs)} runs  (chi2/ndf ~ {chi2/max(1,len(runs)-1):.2f})")
        print()


if __name__ == "__main__":
    main()
