#!/usr/bin/env python3
"""Track-finding efficiency vs cluster energy from the TrackEfficiencyProcessor tag-and-probe, data vs MC.

eff(e+)(E) = N(found e+, found e-) / [N(found e+, found e-) + N(missed e+, found e-)]   vs e+-side cluster E
eff(e-)(E) = N(found e-, found e+) / [N(found e-, found e+) + N(missed e-, found e+)]   vs e--side cluster E
(the opposite-side track is the tag). MC = nominal tritrig + WAB, each sigma/N weighted so the mix matches
data; tritrig-only and WAB-only efficiencies are also shown. Writes eff and data/MC ratio per region to JSON
for reweighting.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import uproot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

BASE = "/sdf/data/hps/physics2021/preselection/pass5/v1/trkeff"
SUMMARY = {
    "tritrig": "/sdf/data/hps/physics2021/mc/hpstr/tritrig_pulser/pass5_v9/HPS_Run2021Pass1_v9_14272_hitSmearKill-reprocessed-merged/summary.json",
    "wab": "/sdf/data/hps/physics2021/mc/hpstr/wab_pulser/pass5_v9/HPS_Run2021Pass1_v9_14272_hitSmearKill-reprocessed-merged/summary.json",
}
REGIONS = ["trkEffFiducial2InTrigClusters", "trkEffFiducialTriCut2InTrigClusters", "trkEffFiducialWABCut2InTrigClusters"]
# (probe, numerator category, denominator-extra category), histogram of the probe cluster energy
PROBES = {"pos": ("clE_pos_foundpos_foundele_h", "clE_pos_misspos_foundele_h"),
          "ele": ("clE_ele_foundpos_foundele_h", "clE_ele_foundpos_missele_h")}


def load(sample, regions):
    """sum over files of each needed histogram: {key: (values, variances, edges)}"""
    out = {}
    files = sorted(glob.glob(f"{BASE}/{sample}/*.root"))
    for f in files:
        r = uproot.open(f)
        for reg in regions:
            for names in PROBES.values():
                for h in names + ("clTime_ele_foundpos_foundele_h", "clTime_pos_foundpos_foundele_h"):
                    k = f"{reg}/{reg}_{h}"
                    if k not in r:
                        continue
                    o = r[k]
                    v, e = o.values(flow=False), o.variances(flow=False)
                    if k in out:
                        out[k] = (out[k][0] + v, out[k][1] + e, out[k][2])
                    else:
                        out[k] = (v, e, o.axis().edges())
    return out, len(files)


def rebin(v, e2, edges, factor):
    n = len(v) // factor * factor
    return (v[:n].reshape(-1, factor).sum(1), e2[:n].reshape(-1, factor).sum(1), edges[: n + 1 : factor])


def eff(num, num_e2, mis, mis_e2):
    den = num + mis
    p = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    # weighted binomial: var(p) = [(1-p)^2 var(num) + p^2 var(mis)] / den^2
    ep = np.where(den > 0, np.sqrt((1 - p) ** 2 * num_e2 + p ** 2 * mis_e2) / np.where(den > 0, den, 1), np.nan)
    return p, ep, den


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rebin", type=int, default=2)
    ap.add_argument("--out", default="plots/trkeff_pass5")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data, nd = load("data", REGIONS)
    mc = {}
    for p in ("tritrig", "wab"):
        h, nf = load(p, REGIONS)
        S = json.load(open(SUMMARY[p]))["summary"]
        # the trkEff jobs ran on a subset of the merged files: scale N_gen by the file fraction
        nlist = sum(1 for _ in open(f"/sdf/data/hps/users/mgignac/software/2021-ana/hpstr/scripts/2021_ana/mc_lists/pass5/{p}.list"))
        w = S["cross_section"] / (S["total_input_files"] * S["n_events_per_file"] * nf / nlist)
        mc[p] = {k: (v * w, e * w * w, ed) for k, (v, e, ed) in h.items()}
        print(f"{p}: {nf}/{nlist} files, weight {w:.4g} pb/event")
    print(f"data: {nd} files")
    mc["tritrig+wab"] = {k: (mc["tritrig"][k][0] + mc["wab"][k][0], mc["tritrig"][k][1] + mc["wab"][k][1], mc["tritrig"][k][2])
                         for k in mc["tritrig"]}

    res = {}
    with PdfPages(out / "trkeff_data_mc.pdf") as pdf:
        for reg in REGIONS:
            res[reg] = {}
            for probe, (hn, hm) in PROBES.items():
                kn, km = f"{reg}/{reg}_{hn}", f"{reg}/{reg}_{hm}"
                if kn not in data:
                    continue
                fig, axs = plt.subplots(3, 1, figsize=(7, 8.5), sharex=True, gridspec_kw=dict(height_ratios=[2, 1, 1]))
                curves = {}
                for name, src, c, mk in (("data", data, "k", "o"), ("tritrig+wab", mc["tritrig+wab"], "tab:red", "s"),
                                         ("tritrig", mc["tritrig"], "tab:blue", "^"), ("wab", mc["wab"], "tab:orange", "v")):
                    vn, en, ed = rebin(*src[kn], args.rebin)
                    vm, em, _ = rebin(*src[km], args.rebin)
                    p, ep, den = eff(vn, en, vm, em)
                    x = 0.5 * (ed[1:] + ed[:-1])
                    ok = den > 0
                    curves[name] = (x, p, ep, den, ed)
                    axs[0].errorbar(x[ok], p[ok], ep[ok], fmt=mk, color=c, ms=3, mfc="none" if name in ("tritrig", "wab") else c, label=name)
                    if name in ("data", "tritrig+wab"):
                        axs[2].stairs(den / max(den.sum(), 1e-12), ed, color=c, label=f"{name} probes")
                xd, pd_, epd, dend, ed = curves["data"]
                _, pm, epm, denm, _ = curves["tritrig+wab"]
                r = pd_ / pm
                er = r * np.sqrt((epd / pd_) ** 2 + (epm / pm) ** 2)
                good = (dend >= 50) & np.isfinite(r)
                axs[1].errorbar(xd[good], r[good], er[good], fmt="ko", ms=3)
                axs[1].axhline(1, color="gray", lw=0.8)
                axs[1].set_ylim(0.7, 1.3)
                axs[1].grid(axis="y", alpha=0.3)
                axs[1].set_ylabel("eff data / MC")
                axs[0].set_ylabel(f"track-finding eff ({'e+' if probe == 'pos' else 'e-'})")
                axs[0].set_ylim(0, 1.05)
                axs[0].legend(fontsize=8)
                axs[0].set_title(f"{reg}: {probe} probe (tag = opposite-side found track)", fontsize=9)
                axs[2].set_ylabel("probe shape")
                axs[2].legend(fontsize=7)
                axs[2].set_xlabel(f"{probe} cluster energy [GeV]")
                fig.tight_layout()
                pdf.savefig(fig)
                fig.savefig(out / f"{reg}_{probe}.pdf")
                plt.close(fig)
                res[reg][probe] = {"edges": ed.tolist(), "eff_data": pd_.tolist(), "err_data": epd.tolist(),
                                   "eff_mc": pm.tolist(), "err_mc": epm.tolist(), "ratio": np.where(good, r, np.nan).tolist(),
                                   "ratio_err": np.where(good, er, np.nan).tolist(), "n_probe_data": dend.tolist()}
                print(f"{reg:40s} {probe}: integrated eff data {np.nansum(pd_ * dend) / dend.sum():.3f}  "
                      f"MC {np.nansum(pm * denm) / denm.sum():.3f}")
        # cluster time check (MC time offset)
        for probe in ("ele", "pos"):
            k = f"{REGIONS[0]}/{REGIONS[0]}_clTime_{probe}_foundpos_foundele_h"
            if k in data:
                fig, ax = plt.subplots(figsize=(7, 4))
                for name, src, c in (("data", data, "k"), ("tritrig+wab", mc["tritrig+wab"], "tab:red")):
                    v, _, ed = src[k]
                    ax.stairs(v / max(v.sum(), 1e-12), ed, color=c, label=name)
                ax.set_xlabel(f"{probe} cluster time [ns]")
                ax.legend()
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)
    json.dump(res, open(out / "trkeff_data_mc.json", "w"), indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
