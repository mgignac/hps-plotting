#!/usr/bin/env python3
"""Compare the stitched mass-sliced LHE background samples with the nominal pass5 samples.

For each process (tritrig, WAB, RAD) and each observable, three panels:
  1. both samples normalised to the data luminosity: stitched slices with w(s) (lhe_slice_weights),
     nominal with sigma / N_generated
  2. stitched / nominal
  3. effective number of MC events per bin, N_eff = (sum w)^2 / sum w^2 (statistical power)
Optionally also shape-only (unit area) ratios.

Both inputs are PreselectAndCategorize2021 outputs with the same config (displaced pass5 by default).
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import uproot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lhe_slice_weights import SliceWeights, SLICE_BRANCH  # noqa: E402

BASE = "/sdf/data/hps/physics2021/preselection/pass5/v1"
NOMINAL_SUMMARY = {
    "tritrig": "/sdf/data/hps/physics2021/mc/hpstr/tritrig_pulser/pass5_v9/HPS_Run2021Pass1_v9_14272_hitSmearKill-reprocessed-merged/summary.json",
    "wab": "/sdf/data/hps/physics2021/mc/hpstr/wab_pulser/pass5_v9/HPS_Run2021Pass1_v9_14272_hitSmearKill-reprocessed-merged/summary.json",
    "rad": "/sdf/data/hps/physics2021/mc/hpstr/rad_pulser/pass5_v9/HPS_Run2021Pass1_v9_14272_hitSmearKill-merged-complete/summary.json",
}
PIECES = {"tritrig": ["incl", "m50", "m100", "m200", "m300"],
          "rad": ["central", "m100", "m200", "m300"],
          "wab": ["central", "m100", "m200", "m300"]}

VARS = {  # name: (expression on arrays, bins, lo, hi, label)
    "vtx_mass": (lambda a: a["vertex./vertex.invM_"], 50, 0.0, 0.25, r"$m_{vtx}$ [GeV]"),
    "psum": (lambda a: a["psum"], 50, 1.0, 4.4, r"$|\vec p_{e^-}+\vec p_{e^+}|$ [GeV]"),
    "ele_p": (lambda a: np.sqrt(a["ele./ele.px_"]**2 + a["ele./ele.py_"]**2 + a["ele./ele.pz_"]**2), 50, 0.0, 3.0, r"$p_{e^-}$ [GeV]"),
    "pos_p": (lambda a: np.sqrt(a["pos./pos.px_"]**2 + a["pos./pos.py_"]**2 + a["pos./pos.pz_"]**2), 50, 0.0, 3.0, r"$p_{e^+}$ [GeV]"),
    "vtx_z": (lambda a: a["vtx_z"], 50, -20.0, 30.0, r"$z_{vtx}$ [mm]"),
}
BRANCHES = ["vertex./vertex.invM_", "psum",
            "ele./ele.px_", "ele./ele.py_", "ele./ele.pz_", "pos./pos.px_", "pos./pos.py_", "pos./pos.pz_"]


def load(files, extra=()):
    out = []
    for f in files:
        t = uproot.open(f)["preselection"]
        a = t.arrays(BRANCHES + list(extra), library="np")
        a["vtx_z"] = np.asarray(t["vertex./vertex.pos_"].array(library="ak")["fZ"])
        out.append(a)
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def hist(x, w, b):
    h, _ = np.histogram(x, b, weights=w)
    e2, _ = np.histogram(x, b, weights=w ** 2)
    return h, e2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sel", default="displaced", choices=["displaced", "prompt"])
    ap.add_argument("--lumi", type=float, default=1.437486, help="data luminosity [pb^-1]")
    ap.add_argument("--rad-nominal-events-per-file", type=float, default=50000.0,
                    help="nominal RAD summary.json has no N/sigma; give events per input file to normalise it")
    ap.add_argument("--out", default="plots/sliced_vs_nominal")
    args = ap.parse_args()
    out = Path(args.out) / args.sel
    out.mkdir(parents=True, exist_ok=True)
    sw = SliceWeights()

    summary = {}
    for proc in ("tritrig", "wab", "rad"):
        sb = SLICE_BRANCH[proc]
        # stitched slices
        parts = []
        for piece in PIECES[proc]:
            files = sorted(glob.glob(f"{BASE}/lhe_slices_3pt74_v1/{args.sel}/{proc}_{piece}/*.root"))
            if files:
                parts.append(load(files, extra=[sb, "gen_n_status3"]))
        sl = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        w_sl = sw.weight(proc, sl[sb]) * args.lumi
        nogen = ~np.isfinite(w_sl)
        w_sl = np.where(nogen, 0.0, w_sl)

        # nominal
        nfiles = sorted(glob.glob(f"{BASE}/nominal/{args.sel}/{proc}/*.root"))
        nom = load(nfiles)
        S = json.load(open(NOMINAL_SUMMARY[proc]))["summary"]
        if "cross_section" in S and "n_events_per_file" in S:
            xs, ngen = S["cross_section"], S["total_input_files"] * S["n_events_per_file"]
        elif proc == "rad" and args.rad_nominal_events_per_file:
            xs = sw.pieces[("rad", "central")]["sigma_pb"]
            ngen = S["total_input_files"] * args.rad_nominal_events_per_file
        else:
            xs = ngen = None
        w_nom = np.full(len(nom[BRANCHES[0]]), (xs / ngen * args.lumi) if xs else np.nan)

        summary[proc] = dict(sliced_selected=int(len(w_sl)), sliced_no_gen=int(nogen.sum()),
                             sliced_yield=float(w_sl.sum()), nominal_selected=int(len(w_nom)),
                             nominal_yield=float(np.nansum(w_nom)) if xs else None,
                             nominal_xsec_pb=xs, nominal_ngen=ngen)
        print(f"{proc}: sliced {len(w_sl)} sel. events ({nogen.sum()} without s), yield {w_sl.sum():.4g};"
              f" nominal {len(w_nom)} sel. events, yield {summary[proc]['nominal_yield']}")

        for name, (fn, nb, lo, hi, lab) in VARS.items():
            b = np.linspace(lo, hi, nb + 1)
            x = 0.5 * (b[1:] + b[:-1])
            hs, es2 = hist(fn(sl), w_sl, b)
            neff_s = np.where(es2 > 0, hs ** 2 / np.where(es2 > 0, es2, 1), 0)
            fig, axs = plt.subplots(3, 1, figsize=(7, 8.5), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1, 1]))
            axs[0].stairs(hs, b, color="tab:red", lw=1.8, label=f"sliced, stitched ({len(w_sl)} sel. ev.)")
            axs[0].fill_between(x, hs - np.sqrt(es2), hs + np.sqrt(es2), step="mid", color="tab:red", alpha=0.25)
            hn = en2 = None
            if xs:
                hn, en2 = hist(fn(nom), w_nom, b)
                axs[0].stairs(hn, b, color="k", lw=1.5, label=f"nominal ({len(w_nom)} sel. ev.)")
                axs[0].fill_between(x, hn - np.sqrt(en2), hn + np.sqrt(en2), step="mid", color="0.5", alpha=0.3)
                ok = (hn > 0) & (hs > 0)
                r = np.where(ok, hs / np.where(hn > 0, hn, 1), np.nan)
                er = r * np.sqrt(np.where(ok, es2 / np.where(hs > 0, hs, 1) ** 2 + en2 / np.where(hn > 0, hn, 1) ** 2, 0))
                axs[1].errorbar(x, r, er, fmt="ko", ms=3)
                rs = r * (hn.sum() / hs.sum())
                axs[1].plot(x, rs, "s", color="tab:blue", ms=3, mfc="none", label="shape only")
                axs[1].legend(fontsize=7, loc="upper right")
                neff_n = np.where(en2 > 0, hn ** 2 / np.where(en2 > 0, en2, 1), 0)
                axs[2].stairs(neff_n, b, color="k", label="nominal")
            axs[1].axhline(1, color="gray", lw=0.8)
            axs[1].set_ylim(0.0, 2.0)
            axs[1].set_ylabel("sliced / nominal")
            axs[2].stairs(neff_s, b, color="tab:red", label="sliced")
            axs[2].set_yscale("log")
            axs[2].set_ylabel(r"$N_{eff}$ / bin")
            axs[2].legend(fontsize=7)
            axs[2].set_xlabel(lab)
            axs[0].set_ylabel(f"Events / {args.lumi:.2f} pb$^{{-1}}$")
            axs[0].set_title(f"{proc}, {args.sel} pass5 preselection", fontsize=10)
            axs[0].legend(fontsize=8)
            if name in ("vtx_mass", "vtx_z"):
                axs[0].set_yscale("log")
            fig.tight_layout()
            fig.savefig(out / f"{proc}_{name}.pdf")
            plt.close(fig)
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
