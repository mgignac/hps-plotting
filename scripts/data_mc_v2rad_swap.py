#!/usr/bin/env python3
"""Which change moves data/MC from v1 to v2rad: the new tritrig generator or the QED radiation?

v2rad tritrig = new generator (full integration, cross-sections 2-4% above v1) + QED radiation;
v2rad WAB     = same generator and cross-sections as v1 + QED radiation only.
Swap one process at a time:
  v1         = TT1 + W1        TT2+W1 = v2rad tritrig + v1 WAB      TT1+W2 = v1 tritrig + v2rad WAB      v2rad = TT2 + W2
W1 = v1 sliced WAB above --wab-split reco mass + nominal below (as in data_mc_v2rad.py); W2 = fully stitched v2rad WAB.
Also MC/MC ratios per process (TT2/TT1, W2/W1) for the rate and shape changes. Regions: inclusive and m_vtx > --mmin.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lhe_slice_weights import SliceWeights, SLICE_BRANCH, SLICE_LO  # noqa: E402
from compare_sliced_nominal import NOMINAL_SUMMARY, PIECES, BASE  # noqa: E402
from dump_tc_mass_json import read_lumi, LUMI_FILE  # noqa: E402
from data_mc_sliced_many import V, read, DATA_DIR  # noqa: E402
from data_mc_v2rad import V2_CSV, V2_DIR, V2_PIECES, Acc  # noqa: E402

VARS = ["psum", "ele_p", "pos_p", "vtx_mass", "p_asym", "opening_angle", "pos_tanlambda", "ele_tanlambda"]
COMBOS = [("v1", "TT1", "W1", "tab:blue", "o"), ("TT2+W1 (new tritrig only)", "TT2", "W1", "tab:green", "s"),
          ("TT1+W2 (new WAB only)", "TT1", "W2", "tab:purple", "^"), ("v2rad", "TT2", "W2", "tab:red", "D")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mmin", type=float, default=0.12)
    ap.add_argument("--wab-split", type=float, default=0.105)
    ap.add_argument("--out", default="plots/v2rad/swap")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    need = sorted({b for n in VARS for b in V[n][0]} | {"psum", "vertex./vertex.invM_"})
    regions = {"incl": -1.0, f"m{1e3 * args.mmin:.0f}": args.mmin}
    acc = Acc(VARS, regions)

    lumi_tab = read_lumi(LUMI_FILE)
    runs = set()
    for f in sorted(glob.glob(f"{DATA_DIR}/*.root")):
        a = read(f, need + ["run_number"])
        k = np.isin(a["run_number"], list(lumi_tab))
        runs |= set(np.unique(a["run_number"][k]).tolist())
        a = {key: v[k] for key, v in a.items()}
        acc.fill("data", a, np.ones(len(a["psum"])), a["vertex./vertex.invM_"])
    L = sum(lumi_tab[r] for r in runs)
    print(f"data lumi {L:.4f}", flush=True)

    sw1, sw2 = SliceWeights(), SliceWeights(manifest=V2_CSV)
    S = json.load(open(NOMINAL_SUMMARY["wab"]))["summary"]
    wnom = S["cross_section"] / (S["total_input_files"] * S["n_events_per_file"]) * L
    for f in sorted(glob.glob(f"{BASE}/nominal/displaced/wab/*.root")):
        a = read(f, need)
        m = a["vertex./vertex.invM_"]
        acc.fill("W1", a, np.where(m < args.wab_split, wnom, np.nan), m)
    for proc, key in (("tritrig", "TT1"), ("wab", "W1")):
        sb = SLICE_BRANCH[proc]
        for p in PIECES[proc]:
            for f in sorted(glob.glob(f"{BASE}/lhe_slices_3pt74_v1/displaced/{proc}_{p}/*.root")):
                a = read(f, need + [sb])
                m = a["vertex./vertex.invM_"]
                w = sw1.weight(proc, a[sb]) * L
                if proc == "wab":
                    w = np.where(m >= args.wab_split, w, np.nan)
                acc.fill(key, a, w, m)
        print(f"loaded {key}", flush=True)
    for proc, key in (("tritrig", "TT2"), ("wab", "W2")):
        sb = SLICE_BRANCH[proc]
        for p in V2_PIECES[proc]:
            for f in sorted(glob.glob(f"{V2_DIR}/{proc}_{p}/*.root")):
                a = read(f, need + [sb])
                s = np.where(a[sb] < 0, SLICE_LO[p], a[sb])
                acc.fill(key, a, sw2.weight(proc, s) * L, a["vertex./vertex.invM_"])
        print(f"loaded {key}", flush=True)

    def get(key, reg, n):
        if key in ("TT1", "TT2", "W1", "W2", "data"):
            return acc.get(key, reg, n)
        return None

    lines = []
    res = {}
    with PdfPages(out / "swap.pdf") as pdf:
        for reg in regions:
            res[reg] = {}
            d0 = get("data", reg, "psum")[0].sum()
            tot = {k: get(k, reg, "psum")[0].sum() for k in ("TT1", "TT2", "W1", "W2")}
            lines.append(f"[{reg}] MC yields: TT1 {tot['TT1']:.0f} TT2 {tot['TT2']:.0f} (TT2/TT1 {tot['TT2'] / tot['TT1']:.3f});  "
                         f"W1 {tot['W1']:.0f} W2 {tot['W2']:.0f} (W2/W1 {tot['W2'] / tot['W1']:.3f})")
            lines.append(f"[{reg}] data/MC: " + ", ".join(f"{lab.split(' ')[0]} {d0 / (tot[t] + tot[w]):.3f}" for lab, t, w, *_ in COMBOS))
            for n in VARS:
                _, _, nb, lo, hi, xlab, logy = V[n]
                b = np.linspace(lo, hi, nb + 1)
                x = 0.5 * (b[1:] + b[:-1])
                d = get("data", reg, n)[0]
                fig, axs = plt.subplots(3, 1, figsize=(7.5, 9.5), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1.3, 1.3]))
                axs[0].errorbar(x, d, np.sqrt(d), fmt="ko", ms=3, label="data")
                res[reg][n] = {}
                for i, (lab, t, w, c, mk) in enumerate(COMBOS):
                    ht, et = get(t, reg, n)
                    hw, ew = get(w, reg, n)
                    h, e2 = ht + hw, et + ew
                    axs[0].stairs(h, b, color=c, lw=1.3, label=lab)
                    ok = (h > 0) & (d > 0)
                    r = np.where(ok, d / np.where(ok, h, 1), np.nan)
                    er = np.where(ok, r * np.sqrt(1 / np.where(ok, d, 1) + e2 / np.where(ok, h, 1) ** 2), np.nan)
                    axs[1].errorbar(x + (i - 1.5) * 0.15 * (b[1] - b[0]), r, er, fmt=mk, color=c, ms=3, mfc="none" if i in (1, 2) else c)
                    res[reg][n][lab] = np.round(r, 4).tolist()
                for (num, den), c, lab in ((("TT2", "TT1"), "tab:green", "tritrig v2rad / v1"), (("W2", "W1"), "tab:purple", "WAB v2rad / v1")):
                    hn, en = get(num, reg, n)
                    hd, ed = get(den, reg, n)
                    ok = (hn > 0) & (hd > 0)
                    r = np.where(ok, hn / np.where(ok, hd, 1), np.nan)
                    er = np.where(ok, r * np.sqrt(en / np.where(ok, hn, 1) ** 2 + ed / np.where(ok, hd, 1) ** 2), np.nan)
                    sc = hd.sum() / hn.sum()
                    axs[2].errorbar(x, r, er, fmt="o", color=c, ms=3, label=f"{lab} (integral {1 / sc:.3f})")
                    axs[2].plot(x, r * sc, "_", color=c, ms=8, mew=1.5)
                    res[reg][n][lab] = np.round(r, 4).tolist()
                axs[1].axhline(1, color="gray", lw=0.8)
                axs[1].set_ylim(0.5, 1.5)
                axs[1].grid(axis="y", alpha=0.3)
                axs[1].set_ylabel("data / MC")
                axs[2].axhline(1, color="gray", lw=0.8)
                axs[2].set_ylim(0.5, 1.5)
                axs[2].grid(axis="y", alpha=0.3)
                axs[2].set_ylabel("MC v2rad / v1 (dash: shape)")
                axs[2].legend(fontsize=7)
                axs[2].set_xlabel(xlab)
                axs[0].legend(fontsize=7)
                axs[0].set_title(f"{n}, {reg}: swap tritrig / WAB between v1 and v2rad", fontsize=9)
                if logy:
                    axs[0].set_yscale("log")
                fig.tight_layout()
                pdf.savefig(fig)
                fig.savefig(out / f"{reg}_{n}.pdf")
                plt.close(fig)
    txt = "\n".join(lines)
    print(txt)
    (out / "summary.txt").write_text(txt + "\n")
    json.dump(res, open(out / "summary.json", "w"), indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
