#!/usr/bin/env python3
"""Radiative fraction f_rad(m_vtx) = RAD / (tritrig + WAB) after the pass5 preselection.

Compares the nominal pass5_v9 14272 samples (old tritrig generator) with the stitched mass-sliced
LHE samples (fixed tritrig generator), plus mixed combinations that isolate each change.

Normalisation:
  sliced          w(s) from lhe_slice_weights (manifest sigma and N_slic_events)
  nominal tritrig, WAB    summary.json cross_section / (total_input_files * n_events_per_file)
  nominal RAD (both)      sigma = mean LHE integrated weight of the 14272 RAD pool, 50000 events per
                          input file (summary.json lacks both; numbers as used in the old analysis)
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import uproot
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lhe_slice_weights import SliceWeights, SLICE_BRANCH  # noqa: E402
from compare_sliced_nominal import NOMINAL_SUMMARY, PIECES, BASE  # noqa: E402

RAD_SIGMA_PB = 3.43e7      # mean "Integrated weight" over the 14272 RAD LHE pool (0.337-0.348e8)
RAD_EVENTS_PER_FILE = 50000
RAD_INPUT_FILES = 400


PSUM_MIN = None
RAD_ELE_ONLY = True


def load_m(files, extra=(), rad=False):
    """vertex mass (+extra branches) after the optional psum cut; for RAD optionally isRadEle only."""
    ms, ex = [], {k: [] for k in extra}
    for f in files:
        a = uproot.open(f)["preselection"].arrays(["vertex./vertex.invM_", "psum", "isRadEle"] + list(extra), library="np")
        keep = np.ones(len(a["psum"]), bool)
        if PSUM_MIN is not None:
            keep &= a["psum"] > PSUM_MIN
        if rad and RAD_ELE_ONLY:
            keep &= a["isRadEle"].astype(bool)
        a = {k: v[keep] for k, v in a.items()}
        ms.append(a["vertex./vertex.invM_"])
        for k in extra:
            ex[k].append(a[k])
    return np.concatenate(ms), {k: np.concatenate(v) for k, v in ex.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sel", default="displaced")
    ap.add_argument("--lumi", type=float, default=1.437486)
    ap.add_argument("--bins", type=int, default=32)
    ap.add_argument("--min", type=float, default=0.03)
    ap.add_argument("--max", type=float, default=0.35)
    ap.add_argument("--ymax", type=float, default=0.16)
    ap.add_argument("--split", type=float, default=0.105, help="WAB/RAD hybrid: sliced above this reco mass, nominal below")
    ap.add_argument("--tritrig-split", type=float, default=0.0,
                    help="tritrig hybrid split (default 0: fixed-generator sliced tritrig at all masses)")
    ap.add_argument("--psum-min", type=float, default=None, help="require psum > this [GeV]")
    ap.add_argument("--all-rad", action="store_true", help="do not require isRadEle in the RAD numerator")
    ap.add_argument("--out", default="plots/sliced_vs_nominal")
    args = ap.parse_args()
    global PSUM_MIN, RAD_ELE_ONLY
    PSUM_MIN, RAD_ELE_ONLY = args.psum_min, not args.all_rad
    tag = ("" if RAD_ELE_ONLY else "_allrad") + (f"_psum{args.psum_min:g}" if args.psum_min else "")
    out = Path(args.out) / args.sel
    out.mkdir(parents=True, exist_ok=True)
    b = np.linspace(args.min, args.max, args.bins + 1)
    x = 0.5 * (b[1:] + b[:-1])
    sw = SliceWeights()

    H = {}  # (proc, version) -> (sum w, sum w^2)

    def fill(key, m, w):
        h, _ = np.histogram(m, b, weights=w)
        e2, _ = np.histogram(m, b, weights=w ** 2)
        H[key] = (h, e2)

    for proc in ("tritrig", "wab", "rad"):
        sb = SLICE_BRANCH[proc]
        ms, ws = [], []
        for piece in PIECES[proc]:
            fs = sorted(glob.glob(f"{BASE}/lhe_slices_3pt74_v1/{args.sel}/{proc}_{piece}/*.root"))
            m, ex = load_m(fs, [sb], rad=(proc == "rad"))
            ms.append(m)
            ws.append(sw.weight(proc, ex[sb]))
        m, w = np.concatenate(ms), np.concatenate(ws)
        fill((proc, "sliced"), m, np.nan_to_num(w) * args.lumi)

    for proc, ntag in (("tritrig", "tritrig"), ("wab", "wab"), ("rad", "rad"), ("rad_recoil_fix", "rad_recoil_fix")):
        fs = sorted(glob.glob(f"{BASE}/nominal/{args.sel}/{ntag}/*.root"))
        if not fs:
            print(f"no nominal {ntag} outputs, skipping")
            continue
        m, _ = load_m(fs, rad=proc.startswith("rad"))
        if proc.startswith("rad"):
            wt = RAD_SIGMA_PB / (RAD_INPUT_FILES * RAD_EVENTS_PER_FILE)
        else:
            S = json.load(open(NOMINAL_SUMMARY[proc]))["summary"]
            wt = S["cross_section"] / (S["total_input_files"] * S["n_events_per_file"])
        fill((proc if proc != "rad" else "rad", "nominal") if proc != "rad_recoil_fix" else ("rad", "nominal_recoil_fix"),
             m, np.full(len(m), wt * args.lumi))

    # hybrids: sliced above the split, nominal below. Below the split RAD uses the recoil-fixed
    # nominal sample (same generator fix as the sliced RAD), never the old recoil-less one.
    for proc, split, low in (("tritrig", args.tritrig_split, ("tritrig", "nominal")),
                             ("wab", args.split, ("wab", "nominal")),
                             ("rad", args.split, ("rad", "nominal_recoil_fix"))):
        hi = x >= split
        hs, es = H[(proc, "sliced")]
        hn, en = H[low]
        H[(proc, "hybrid")] = (np.where(hi, hs, hn), np.where(hi, es, en))

    def frac(rad, tt, wab):
        (r, re), (t, te), (w, we) = H[rad], H[tt], H[wab]
        d = t + w
        f = np.where(d > 0, r / np.where(d > 0, d, 1), np.nan)
        ef = f * np.sqrt(np.where(r > 0, re / np.where(r > 0, r, 1) ** 2, 0) + (te + we) / np.where(d > 0, d, 1) ** 2)
        tot = r.sum() / d.sum()
        return f, ef, tot

    combos = [
        ("old: all nominal (analysis so far)", ("rad", "nominal"), ("tritrig", "nominal"), ("wab", "nominal"), "k", "o"),
        ("old, recoil-fix RAD", ("rad", "nominal_recoil_fix"), ("tritrig", "nominal"), ("wab", "nominal"), "0.5", "s"),
        ("new: fixed tritrig all m; RAD, WAB sliced above %.0f MeV" % (1e3 * args.split), ("rad", "hybrid"), ("tritrig", "hybrid"), ("wab", "hybrid"), "tab:red", "D"),
    ]
    res = {"bins_GeV": b.tolist(), "selection": args.sel, "lumi_pb": args.lumi, "fractions": {}}
    fig, axs = plt.subplots(2, 1, figsize=(7, 7), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    f_old = None
    for lab, r, t, w, c, mk in combos:
        if r not in H:
            continue
        f, ef, tot = frac(r, t, w)
        res["fractions"][lab] = dict(f=f.tolist(), err=ef.tolist(), integrated=float(tot))
        axs[0].errorbar(x, f, ef, fmt=mk, color=c, ms=4, mfc="none" if mk != "o" else c, label=f"{lab}")
        if f_old is None:
            f_old = f
        else:
            axs[1].errorbar(x, f / f_old, ef / f_old, fmt=mk, color=c, ms=4, mfc="none")
        print(f"{lab:55s} integrated {tot:.4f}   " + " ".join(f"{v:.3f}" for v in f))
    axs[1].axvline(args.split, color="gray", ls=":", lw=0.8)
    axs[0].axvline(args.split, color="gray", ls=":", lw=0.8)
    axs[1].axhline(1, color="gray", lw=0.8)
    axs[1].set_ylabel("ratio to old")
    axs[1].set_ylim(0, 3)
    axs[1].set_xlabel(r"$m_{vtx}$ [GeV]")
    axs[0].set_ylabel(r"$f_{rad}$ = RAD (isRadEle) / (tritrig + WAB)")
    axs[0].set_title(f"radiative fraction ({'isRadEle' if RAD_ELE_ONLY else 'all RAD'}), {args.sel} pass5 preselection"
                     + (f", psum > {args.psum_min:g} GeV" if args.psum_min else ""), fontsize=10)
    axs[0].legend(fontsize=7)
    axs[0].set_ylim(0, args.ymax)
    axs[0].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.02))
    axs[0].yaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(0.005))
    axs[0].grid(axis="y", which="major", alpha=0.4)
    axs[0].grid(axis="y", which="minor", alpha=0.15)
    fig.tight_layout()
    fig.savefig(out / f"radiative_fraction{tag}.pdf")
    json.dump(res, open(out / f"radiative_fraction{tag}.json", "w"), indent=1)
    print(f"wrote {out}/radiative_fraction{tag}.pdf")


if __name__ == "__main__":
    main()
