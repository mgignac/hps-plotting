#!/usr/bin/env python3
"""Data vs MC with the old (nominal) and new (mass-sliced) background samples, displaced pass5.

  old MC  = nominal tritrig + nominal WAB                    (sigma / N_gen)
  new MC  = sliced tritrig (stitched, all masses)
            + WAB: sliced above --wab-split in reco mass, nominal below
Both normalised to the data luminosity (per-run lumi.txt over the runs present in the data files).
Panels: distributions, data/MC for both, and the MC N_eff per bin.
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
from compare_sliced_nominal import NOMINAL_SUMMARY, PIECES, BASE  # noqa: E402
from dump_tc_mass_json import read_lumi, LUMI_FILE  # noqa: E402

DATA_DIR = "/sdf/data/hps/physics2021/preselection/pass6dev/v1/data_1pc_noRunScale"
BR = ["vertex./vertex.invM_", "psum", "ele./ele.px_", "ele./ele.py_", "ele./ele.pz_",
      "pos./pos.px_", "pos./pos.py_", "pos./pos.pz_"]
VARS = {
    "vtx_mass": (lambda a: a["vertex./vertex.invM_"], 60, 0.0, 0.30, r"$m_{vtx}$ [GeV]", True),
    "psum": (lambda a: a["psum"], 50, 1.0, 4.4, r"$p_{sum}$ [GeV]", False),
    "ele_p": (lambda a: np.sqrt(a["ele./ele.px_"]**2 + a["ele./ele.py_"]**2 + a["ele./ele.pz_"]**2), 50, 0.0, 3.5, r"$p_{e^-}$ [GeV]", False),
    "pos_p": (lambda a: np.sqrt(a["pos./pos.px_"]**2 + a["pos./pos.py_"]**2 + a["pos./pos.pz_"]**2), 50, 0.0, 3.5, r"$p_{e^+}$ [GeV]", False),
    "vtx_z": (lambda a: a["vtx_z"], 50, -20.0, 30.0, r"$z_{vtx}$ [mm]", True),
}


def load(files, extra=(), psum_min=None):
    out = []
    for f in files:
        t = uproot.open(f)["preselection"]
        a = t.arrays(BR + list(extra), library="np")
        a["vtx_z"] = np.asarray(t["vertex./vertex.pos_"].array(library="ak")["fZ"])
        if psum_min is not None:
            k = a["psum"] > psum_min
            a = {key: v[k] for key, v in a.items()}
        out.append(a)
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--psum-min", type=float, default=None)
    ap.add_argument("--wab-split", type=float, default=0.105)
    ap.add_argument("--out", default="plots/sliced_vs_nominal/data_mc")
    args = ap.parse_args()
    tag = f"_psum{args.psum_min:g}" if args.psum_min else ""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    dfiles = sorted(glob.glob(f"{DATA_DIR}/*.root"))
    data = load(dfiles, ["run_number"], args.psum_min)
    runs = np.unique(data["run_number"])
    lumi_tab = read_lumi(LUMI_FILE)
    missing = [int(r) for r in runs if int(r) not in lumi_tab]
    if missing:
        print(f"WARNING: no lumi for runs {missing}; dropping them")
        k = ~np.isin(data["run_number"], missing)
        data = {key: v[k] for key, v in data.items()}
        runs = np.unique(data["run_number"])
    L = sum(lumi_tab[int(r)] for r in runs)
    print(f"data: {len(data['psum'])} events, {len(runs)} runs, lumi {L:.4f} pb^-1")

    sw = SliceWeights()
    mc = {}
    for proc in ("tritrig", "wab"):
        sb = SLICE_BRANCH[proc]
        fs = sum([sorted(glob.glob(f"{BASE}/lhe_slices_3pt74_v1/displaced/{proc}_{p}/*.root")) for p in PIECES[proc]], [])
        a = load(fs, [sb], args.psum_min)
        a["w"] = np.nan_to_num(sw.weight(proc, a[sb])) * L
        mc[(proc, "sliced")] = a
        n = load(sorted(glob.glob(f"{BASE}/nominal/displaced/{proc}/*.root")), (), args.psum_min)
        S = json.load(open(NOMINAL_SUMMARY[proc]))["summary"]
        n["w"] = np.full(len(n["psum"]), S["cross_section"] / (S["total_input_files"] * S["n_events_per_file"]) * L)
        mc[(proc, "nominal")] = n
    # WAB hybrid in reco mass
    ws, wn = mc[("wab", "sliced")], mc[("wab", "nominal")]
    ks = ws["vertex./vertex.invM_"] >= args.wab_split
    kn = wn["vertex./vertex.invM_"] < args.wab_split
    mc[("wab", "hybrid")] = {k: np.concatenate([ws[k][ks], wn[k][kn]]) for k in ws if k in wn}
    stacks = {"old": [("tritrig", "nominal"), ("wab", "nominal")],
              "new": [("tritrig", "sliced"), ("wab", "hybrid")]}

    summary = {"lumi_pb": L, "runs": [int(r) for r in runs], "n_data": int(len(data["psum"])), "psum_min": args.psum_min}
    for s, parts in stacks.items():
        summary[f"yield_{s}"] = {f"{p}_{v}": float(mc[(p, v)]["w"].sum()) for p, v in parts}
        summary[f"data_over_{s}"] = len(data["psum"]) / sum(mc[(p, v)]["w"].sum() for p, v in parts)
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=1))

    for name, (fn, nb, lo, hi, lab, logy) in VARS.items():
        b = np.linspace(lo, hi, nb + 1)
        x = 0.5 * (b[1:] + b[:-1])
        hd, _ = np.histogram(fn(data), b)
        fig, axs = plt.subplots(3, 1, figsize=(7, 8.5), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1.1, 0.9]))
        axs[0].errorbar(x, hd, np.sqrt(hd), fmt="ko", ms=3, label=f"data ({L:.2f} pb$^{{-1}}$)")
        for s, c in (("old", "tab:blue"), ("new", "tab:red")):
            h = np.zeros(nb); e2 = np.zeros(nb); comp = {}
            for p, v in stacks[s]:
                a = mc[(p, v)]
                hh, _ = np.histogram(fn(a), b, weights=a["w"]); ee, _ = np.histogram(fn(a), b, weights=a["w"] ** 2)
                h += hh; e2 += ee; comp[p] = hh
            axs[0].stairs(h, b, color=c, lw=1.6, label=f"{s} MC: tritrig + WAB")
            axs[0].stairs(comp["wab"], b, color=c, lw=1.0, ls="--", label=f"{s} WAB")
            ok = h > 0
            r = np.where(ok, hd / np.where(ok, h, 1), np.nan)
            er = np.where(ok & (hd > 0), r * np.sqrt(1 / np.maximum(hd, 1) + e2 / np.where(ok, h, 1) ** 2), np.nan)
            axs[1].errorbar(x + (0.15 if s == "new" else -0.15) * (b[1] - b[0]), r, er, fmt="o", color=c, ms=3,
                            label=f"data / {s}  (integral {hd.sum() / h.sum():.3f})")
            axs[2].stairs(np.where(e2 > 0, h ** 2 / np.where(e2 > 0, e2, 1), 0), b, color=c, label=s)
        axs[1].axhline(1, color="gray", lw=0.8)
        axs[1].set_ylim(0.5, 1.5)
        axs[1].set_ylabel("data / MC")
        axs[1].legend(fontsize=7)
        axs[1].grid(axis="y", alpha=0.3)
        axs[2].set_yscale("log")
        axs[2].set_ylabel(r"MC $N_{eff}$/bin")
        axs[2].legend(fontsize=7)
        axs[2].set_xlabel(lab)
        axs[0].set_ylabel("Events / bin")
        axs[0].set_title("displaced pass5, 1% data" + (f", psum > {args.psum_min:g} GeV" if args.psum_min else ""), fontsize=10)
        axs[0].legend(fontsize=8)
        if logy:
            axs[0].set_yscale("log")
        fig.tight_layout()
        fig.savefig(out / f"{name}{tag}.pdf")
        plt.close(fig)
    json.dump(summary, open(out / f"summary{tag}.json", "w"), indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
