#!/usr/bin/env python3
"""Data vs MC, displaced pass5 preselection: v2rad mass-sliced samples (QED radiation, Kuraev-Fadin; full tritrig
integration) against the earlier MC.

  old   = nominal tritrig + nominal WAB                                  (sigma / N_gen)
  v1    = lhe_slices_3pt74_v1 tritrig (stitched) + WAB (sliced above --wab-split reco mass, nominal below)
  v2rad = lhe_slices_3pt74_v2 v2rad tritrig + WAB, both fully stitched from the frozen snapshot
          hpstr_files_v2rad_snapshot_20261206.csv: w(s) = 1 / sum_{lo_k <= s} L_k, L_k = sum N_slic / sigma, s = truth
          gen_s_ee (tritrig) / gen_s_egamma (WAB); events without status-3 particles get their piece's lower edge.

All normalised to the data luminosity. MC errors from sum w^2. One page per variable and region (inclusive and
m_vtx > --mmin): distributions, data/MC, MC N_eff, and the v2rad composition by process and truth-s region.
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
from data_mc_sliced_many import V, read, DATA_DIR, DEFAULT  # noqa: E402

V2_CSV = "/sdf/data/hps/users/mgignac/run/lhe_slices_3pt74_v2/downstream/hpstr_files_v2rad_snapshot_20261206.csv"
V2_DIR = f"{BASE}/lhe_slices_3pt74_v2/displaced"
V2_PIECES = {"tritrig": ["incl", "m50", "m100", "m200", "m300"], "wab": ["central", "m50", "m100", "m200", "m300"]}
VARS = ["psum", "ele_p", "pos_p", "vtx_mass", "psum_scalar", "p_asym", "opening_angle", "ele_tanlambda",
        "pos_tanlambda", "vtx_z", "ele_clE", "pos_clE", "ele_EoverP", "pos_EoverP"]
# v2rad composition: (process, s_lo, s_hi, label)
COMPONENTS = [("tritrig", 0.0, 0.05, "tritrig s<50"), ("tritrig", 0.05, 0.10, "tritrig 50-100"),
              ("tritrig", 0.10, 9.0, "tritrig s>=100"), ("wab", 0.0, 0.10, "WAB s<100"), ("wab", 0.10, 9.0, "WAB s>=100")]
MC = ["old", "v1", "v2rad"]
COLORS = {"old": "tab:gray", "v1": "tab:blue", "v2rad": "tab:red"}


class Acc:
    """sum w and sum w^2 per (set, region, variable)"""

    def __init__(self, names, regions):
        self.names, self.regions = names, regions
        self.h = {}

    def fill(self, key, a, w, mass):
        for reg, mmin in self.regions.items():
            k = np.isfinite(w) & (mass > mmin)
            for n in self.names:
                _, fn, nb, lo, hi, *_ = V[n]
                b = np.linspace(lo, hi, nb + 1)
                x = np.clip(fn(a)[k], lo, hi - 1e-9 * (hi - lo))
                h = np.histogram(x, b, weights=w[k])[0]
                e = np.histogram(x, b, weights=w[k] ** 2)[0]
                kk = (key, reg, n)
                if kk in self.h:
                    self.h[kk] = (self.h[kk][0] + h, self.h[kk][1] + e)
                else:
                    self.h[kk] = (h, e)

    def get(self, key, reg, n):
        nb = V[n][2]
        return self.h.get((key, reg, n), (np.zeros(nb), np.zeros(nb)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mmin", type=float, default=0.12, help="second region: m_vtx > this [GeV]")
    ap.add_argument("--wab-split", type=float, default=0.105)
    ap.add_argument("--vars", default="default", help="'default' (psum-focused set) or 'all' (curated many-variable set)")
    ap.add_argument("--out", default="plots/v2rad/data_mc")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = list(dict.fromkeys(VARS + (DEFAULT if args.vars == "all" else [])))
    need = sorted({b for n in names for b in V[n][0]} | {"psum", "vertex./vertex.invM_"})
    regions = {"incl": -1.0, f"m{1e3 * args.mmin:.0f}": args.mmin}
    acc = Acc(names, regions)
    lines = []

    # data
    lumi_tab = read_lumi(LUMI_FILE)
    runs = set()
    nd = 0
    for f in sorted(glob.glob(f"{DATA_DIR}/*.root")):
        a = read(f, need + ["run_number"])
        k = np.isin(a["run_number"], list(lumi_tab))
        runs |= set(np.unique(a["run_number"][k]).tolist())
        a = {key: v[k] for key, v in a.items()}
        nd += len(a["psum"])
        acc.fill("data", a, np.ones(len(a["psum"])), a["vertex./vertex.invM_"])
    L = sum(lumi_tab[r] for r in runs)
    lines.append(f"data: {nd} events, {len(runs)} runs, lumi {L:.4f} pb^-1")
    print(lines[-1], flush=True)

    # old and v1
    sw1 = SliceWeights()
    for proc in ("tritrig", "wab"):
        S = json.load(open(NOMINAL_SUMMARY[proc]))["summary"]
        wnom = S["cross_section"] / (S["total_input_files"] * S["n_events_per_file"]) * L
        for f in sorted(glob.glob(f"{BASE}/nominal/displaced/{proc}/*.root")):
            a = read(f, need)
            m = a["vertex./vertex.invM_"]
            w = np.full(len(m), wnom)
            acc.fill("old", a, w, m)
            if proc == "wab":
                acc.fill("v1", a, np.where(m < args.wab_split, w, np.nan), m)
        sb = SLICE_BRANCH[proc]
        for p in PIECES[proc]:
            for f in sorted(glob.glob(f"{BASE}/lhe_slices_3pt74_v1/displaced/{proc}_{p}/*.root")):
                a = read(f, need + [sb])
                m = a["vertex./vertex.invM_"]
                w = sw1.weight(proc, a[sb]) * L
                if proc == "wab":
                    w = np.where(m >= args.wab_split, w, np.nan)
                acc.fill("v1", a, w, m)
        print(f"loaded old/v1 {proc}", flush=True)

    # v2rad
    sw2 = SliceWeights(manifest=V2_CSV)
    lines.append("v2rad pieces (snapshot): " + ", ".join(f"{pr}_{pc} L={p['L']:.3g}/pb ({p['files']} files)"
                                                       for (pr, pc), p in sorted(sw2.pieces.items())))
    for proc in ("tritrig", "wab"):
        sb = SLICE_BRANCH[proc]
        for p in V2_PIECES[proc]:
            files = sorted(glob.glob(f"{V2_DIR}/{proc}_{p}/*.root"))
            nexp = sw2.pieces[(proc, p)]["files"]
            nlow = nmiss = nev = 0
            for f in files:
                a = read(f, need + [sb])
                s = a[sb].astype(float)
                nmiss += int(np.sum(s < 0))
                s = np.where(s < 0, SLICE_LO[p], s)
                nlow += int(np.sum(s < SLICE_LO[p] - 1e-3))
                nev += len(s)
                m = a["vertex./vertex.invM_"]
                w = sw2.weight(proc, s) * L
                acc.fill("v2rad", a, w, m)
                for cp, lo, hi, lab in COMPONENTS:
                    if cp == proc:
                        acc.fill(f"v2rad:{lab}", a, np.where((s >= lo) & (s < hi), w, np.nan), m)
            lines.append(f"  v2rad {proc}_{p}: {len(files)}/{nexp} preselected files, {nev} events, "
                         f"{nmiss} without status-3 (set to lo), {nlow} with s below the piece edge")
            print(lines[-1], flush=True)

    # plots
    summary = {"lumi_pb": L, "regions": {}}
    with PdfPages(out / "data_mc_v2rad.pdf") as pdf:
        for reg in regions:
            summary["regions"][reg] = {}
            d0 = acc.get("data", reg, "psum")[0].sum()
            tot = {k: acc.get(k, reg, "psum")[0].sum() for k in MC}
            lines.append(f"[{reg}] data {d0:.0f}; MC " + ", ".join(f"{k} {tot[k]:.0f} (data/MC {d0 / tot[k]:.3f})" for k in MC))
            comp = {lab: acc.get(f"v2rad:{lab}", reg, "psum")[0].sum() / tot["v2rad"] for *_, lab in COMPONENTS}
            lines.append(f"[{reg}] v2rad composition: " + ", ".join(f"{k} {v:.3f}" for k, v in comp.items()))
            summary["regions"][reg]["integrals"] = {"data": d0, **tot}
            summary["regions"][reg]["v2rad_composition"] = comp
            for n in names:
                _, _, nb, lo, hi, lab, logy = V[n]
                b = np.linspace(lo, hi, nb + 1)
                x = 0.5 * (b[1:] + b[:-1])
                d = acc.get("data", reg, n)[0]
                fig, axs = plt.subplots(4, 1, figsize=(7.5, 11), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1.1, 0.7, 1.4]))
                axs[0].errorbar(x, d, np.sqrt(d), fmt="ko", ms=3, label=f"data ({d.sum():.0f})")
                row = {}
                for i, k in enumerate(MC):
                    h, e2 = acc.get(k, reg, n)
                    axs[0].stairs(h, b, color=COLORS[k], lw=1.5, label=f"{k} ({h.sum():.0f})")
                    ok = (h > 0) & (d > 0)
                    r = np.where(ok, d / np.where(ok, h, 1), np.nan)
                    er = np.where(ok, r * np.sqrt(1 / np.where(ok, d, 1) + e2 / np.where(ok, h, 1) ** 2), np.nan)
                    axs[1].errorbar(x + (i - 1) * 0.22 * (b[1] - b[0]), r, er, fmt="o", color=COLORS[k], ms=3)
                    neff = np.where(e2 > 0, h ** 2 / np.where(e2 > 0, e2, 1), 0)
                    axs[2].stairs(np.maximum(neff, 0.5), b, color=COLORS[k])
                    s = d.sum() / h.sum() if h.sum() > 0 else np.nan
                    good = (d >= 20) & (h > 0)
                    chi2 = np.sum(((d - s * h) ** 2 / (d + s * s * e2))[good]) / max(good.sum() - 1, 1)
                    row[k] = dict(ratio=np.round(r, 4).tolist(), chi2ndf_shape=float(chi2))
                summary["regions"][reg][n] = row
                # v2rad composition (stacked)
                bottom = np.zeros(nb)
                for (cp, _, _, clab), c in zip(COMPONENTS, ("#fdd49e", "#fc8d59", "#d7301f", "#9ecae1", "#3182bd")):
                    h = acc.get(f"v2rad:{clab}", reg, n)[0]
                    axs[3].bar(x, h, width=b[1] - b[0], bottom=bottom, color=c, label=clab, align="center")
                    bottom += h
                axs[3].errorbar(x, d, np.sqrt(d), fmt="ko", ms=2)
                axs[1].axhline(1, color="gray", lw=0.8)
                axs[1].set_ylim(0.5, 1.5)
                axs[1].grid(axis="y", alpha=0.3)
                axs[1].set_ylabel("data / MC")
                axs[2].set_yscale("log")
                axs[2].set_ylabel(r"MC $N_{eff}$")
                axs[3].set_ylabel("v2rad by truth s")
                axs[3].legend(fontsize=6, ncol=3)
                axs[3].set_xlabel(lab)
                axs[0].set_title(f"{n}, {reg}: data vs old / v1 / v2rad MC (displaced pass5, L = {L:.3f} pb$^{{-1}}$)", fontsize=9)
                axs[0].legend(fontsize=7)
                if logy:
                    axs[0].set_yscale("log")
                    axs[3].set_yscale("log")
                fig.tight_layout()
                pdf.savefig(fig)
                fig.savefig(out / f"{reg}_{n}.pdf")
                plt.close(fig)
    lines.append(f"{'variable':16s} " + " ".join(f"{reg + ':' + k:>16s}" for reg in regions for k in MC) + "   (shape chi2/ndf)")
    for n in names:
        lines.append(f"{n:16s} " + " ".join(f"{summary['regions'][reg][n][k]['chi2ndf_shape']:16.1f}" for reg in regions for k in MC))
    txt = "\n".join(lines)
    print(txt)
    (out / "summary.txt").write_text(txt + "\n")
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
