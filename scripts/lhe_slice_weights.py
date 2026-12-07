#!/usr/bin/env python3
"""Stitching weights for the 3.74 GeV mass-sliced LHE background samples.

Each piece k (process + slice) covers the slicing variable s >= lo_k and has the effective
luminosity L_k = N_k / sigma_k, with N_k the summed N_slic_events and sigma_k the piece's sigma_pb
in the production manifest (hpstr_files.csv). An event of a process with slicing value s gets

    w(s) = 1 / sum_{k: lo_k <= s} L_k        [pb per event]

whichever piece it came from; predicted counts = sum w * L_data. N_k counts events before the
hodoscope pre-filter, so filter, trigger and selection efficiencies are already in the sample.

The slicing variable is stored by PreselectAndCategorize2021:
    tritrig, RAD -> gen_s_ee      WAB -> gen_s_egamma      (GeV; -1 if no status-3 copies)

Usage as a module:
    from lhe_slice_weights import SliceWeights
    sw = SliceWeights()                       # default manifest
    w = sw.weight("wab", s_array)             # numpy array, NaN where s < 0
Run as a script to print the per-piece table.
"""
import csv
from collections import defaultdict

import numpy as np

DEFAULT_CSV = ("/sdf/data/hps/users/mgignac/software/2021-ana/hpstr/scripts/2021_ana/"
               "mc_lists/pass5/lhe_slices_3pt74_v1/hpstr_files.csv")
SLICE_LO = {"incl": 0.0, "central": 0.0, "m50": 0.05, "m100": 0.10, "m200": 0.20, "m300": 0.30}  # GeV
SLICE_BRANCH = {"tritrig": "gen_s_ee", "rad": "gen_s_ee", "wab": "gen_s_egamma"}


class SliceWeights:
    def __init__(self, manifest=DEFAULT_CSV, pieces=None):
        """pieces: optional {process: [piece, ...]} restricting which pieces are combined."""
        rows = defaultdict(list)
        with open(manifest) as f:
            for r in csv.DictReader(f):
                rows[(r["process"], r["piece"])].append(r)
        self.pieces = {}
        for (proc, piece), rs in rows.items():
            if pieces is not None and piece not in pieces.get(proc, []):
                continue
            n = sum(float(r["N_slic_events"]) for r in rs)
            sig = np.mean([float(r["sigma_pb"]) for r in rs])
            self.pieces[(proc, piece)] = dict(lo=SLICE_LO[piece], N=n, sigma_pb=sig, L=n / sig, files=len(rs))

    def lumi_sum(self, process, s):
        """sum_{k: lo_k <= s} L_k for each s (array)."""
        s = np.asarray(s, dtype=float)
        tot = np.zeros_like(s)
        for (proc, _), p in self.pieces.items():
            if proc == process:
                tot += np.where(s >= p["lo"], p["L"], 0.0)
        return tot

    def weight(self, process, s):
        """Per-event weight [pb]; NaN for events without a slicing value (s < 0)."""
        s = np.asarray(s, dtype=float)
        tot = self.lumi_sum(process, s)
        return np.where((s >= 0) & (tot > 0), 1.0 / np.where(tot > 0, tot, 1.0), np.nan)

    def table(self):
        lines = [f"{'process':8s} {'piece':8s} {'lo[GeV]':>7s} {'files':>5s} {'N_k':>11s} {'sigma_pb':>11s} {'L_k [pb^-1]':>12s}"]
        for (proc, piece), p in sorted(self.pieces.items(), key=lambda kv: (kv[0][0], kv[1]["lo"])):
            lines.append(f"{proc:8s} {piece:8s} {p['lo']:7.2f} {p['files']:5d} {p['N']:11.0f} {p['sigma_pb']:11.4g} {p['L']:12.4g}")
        return "\n".join(lines)


if __name__ == "__main__":
    sw = SliceWeights()
    print(sw.table())
    print("\nsum of L_k covering s [pb^-1]:")
    for proc in ("tritrig", "rad", "wab"):
        print(f"  {proc:8s}", "  ".join(f"s>={lo:.2f}: {sw.lumi_sum(proc, [lo + 1e-9])[0]:.4g}"
                                        for lo in sorted({p['lo'] for (pr, _), p in sw.pieces.items() if pr == proc})))
