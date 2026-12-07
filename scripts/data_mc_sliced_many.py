#!/usr/bin/env python3
"""Data vs old (nominal) and new (mass-sliced) MC for many kinematic variables, displaced pass5.

Same samples and normalisation as data_mc_sliced.py:
  old MC = nominal tritrig + nominal WAB
  new MC = sliced tritrig (stitched, all masses) + WAB (sliced above --wab-split reco mass, nominal below)
Histograms are filled file by file, so the full 1% data set fits in memory.
Output: one multi-page PDF (all variables), one PDF per variable, and a summary table of
chi2/ndf (data vs each MC, stat. errors of both) and data/MC integrals.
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
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lhe_slice_weights import SliceWeights, SLICE_BRANCH  # noqa: E402
from compare_sliced_nominal import NOMINAL_SUMMARY, PIECES, BASE  # noqa: E402
from dump_tc_mass_json import read_lumi, LUMI_FILE  # noqa: E402

DATA_DIR = "/sdf/data/hps/physics2021/preselection/pass6dev/v1/data_1pc_noRunScale"
E, P = "ele./ele.", "pos./pos."
ET, PT = "ele./ele.track_/ele.track_.", "pos./pos.track_/pos.track_."
EC, PC = "ele./ele.cluster_/ele.cluster_.", "pos./pos.cluster_/pos.cluster_."


def mag(a, pre):
    return np.sqrt(a[pre + "px_"] ** 2 + a[pre + "py_"] ** 2 + a[pre + "pz_"] ** 2)


def tmag(a, pre):
    return np.sqrt(a[pre + "px_"] ** 2 + a[pre + "py_"] ** 2 + a[pre + "pz_"] ** 2)


# name: (branches, function, nbins, lo, hi, label, logy)
V = {}


def var(name, branches, fn, nb, lo, hi, label, logy=False):
    V[name] = (list(branches), fn, nb, lo, hi, label, logy)


MOM = [E + "px_", E + "py_", E + "pz_", P + "px_", P + "py_", P + "pz_"]
# --- pair / vertex
var("vtx_mass", ["vertex./vertex.invM_"], lambda a: a["vertex./vertex.invM_"], 60, 0, 0.3, r"$m_{vtx}$ [GeV]", True)
var("vtx_mass_err", ["vertex./vertex.invMerr_"], lambda a: a["vertex./vertex.invMerr_"], 50, 0, 0.01, r"$\sigma_{m}$ [GeV]", True)
var("psum", ["psum"], lambda a: a["psum"], 50, 1.0, 4.4, r"$p_{sum}$ [GeV]")
var("psum_scalar", ["psum_scalar"], lambda a: a["psum_scalar"], 50, 1.0, 4.4, r"$|p_{e^-}|+|p_{e^+}|$ [GeV]")
var("p_asym", MOM, lambda a: (mag(a, E) - mag(a, P)) / (mag(a, E) + mag(a, P)), 50, -1, 1, r"$(p_{e^-}-p_{e^+})/(p_{e^-}+p_{e^+})$")
var("opening_angle", ["epem_opening_angle"], lambda a: a["epem_opening_angle"], 50, 0, 0.2, r"$e^+e^-$ opening angle [rad]")
var("vtx_px_over_pz", ["vertex./vertex.p_"], lambda a: a["vtx_p_x"] / a["vtx_p_z"], 50, -0.02, 0.06, r"$p_x/p_z$ (V0)")
var("vtx_py_over_pz", ["vertex./vertex.p_"], lambda a: a["vtx_p_y"] / a["vtx_p_z"], 50, -0.02, 0.02, r"$p_y/p_z$ (V0)")
var("vtx_x", ["vertex./vertex.pos_"], lambda a: a["vtx_x"], 50, -3, 3, r"$x_{vtx}$ [mm]", True)
var("vtx_y", ["vertex./vertex.pos_"], lambda a: a["vtx_y"], 50, -1.5, 1.5, r"$y_{vtx}$ [mm]", True)
var("vtx_z", ["vertex./vertex.pos_"], lambda a: a["vtx_z"], 50, -20, 30, r"$z_{vtx}$ [mm]", True)
var("vtx_chi2", ["vertex./vertex.chi2_"], lambda a: a["vertex./vertex.chi2_"], 50, 0, 20, r"vertex $\chi^2$", True)
var("vtx_proj_sig", ["vtx_proj_sig"], lambda a: a["vtx_proj_sig"], 50, 0, 10, "vertex projection significance", True)
var("min_y0", ["min_y0"], lambda a: a["min_y0"], 50, 0, 1.5, r"min $|y_0|$ [mm]", True)
var("recoil_theta", ["recoil_theta"], lambda a: a["recoil_theta"], 50, 0, 100, "recoil_theta", True)
# --- per-track
for t, pre, tr, cl, lab in (("ele", E, ET, EC, "e^-"), ("pos", P, PT, PC, "e^+")):
    var(f"{t}_p", [pre + "px_", pre + "py_", pre + "pz_"], (lambda pre: lambda a: mag(a, pre))(pre), 50, 0, 3.5, rf"$p_{{{lab}}}$ [GeV]")
    var(f"{t}_pt", [pre + "px_", pre + "py_"], (lambda pre: lambda a: np.hypot(a[pre + "px_"], a[pre + "py_"]))(pre), 50, 0, 0.15, rf"$p_T({lab})$ [GeV]")
    var(f"{t}_tanlambda", [tr + "tan_lambda_"], (lambda tr: lambda a: a[tr + "tan_lambda_"])(tr), 60, -0.075, 0.075, rf"$\tan\lambda({lab})$")
    var(f"{t}_abs_tanlambda", [tr + "tan_lambda_"], (lambda tr: lambda a: np.abs(a[tr + "tan_lambda_"]))(tr), 50, 0, 0.075, rf"$|\tan\lambda({lab})|$")
    var(f"{t}_phi0", [tr + "phi0_"], (lambda tr: lambda a: a[tr + "phi0_"])(tr), 60, -0.15, 0.15, rf"$\phi_0({lab})$")
    var(f"{t}_d0", [tr + "d0_"], (lambda tr: lambda a: a[tr + "d0_"])(tr), 50, -3, 3, rf"$d_0({lab})$ [mm]", True)
    var(f"{t}_z0", [tr + "z0_"], (lambda tr: lambda a: a[tr + "z0_"])(tr), 50, -1.5, 1.5, rf"$z_0({lab})$ [mm]", True)
    var(f"{t}_chi2ndf", [tr + "chi2_", tr + "ndf_"], (lambda tr: lambda a: a[tr + "chi2_"] / np.maximum(a[tr + "ndf_"], 1))(tr), 50, 0, 8, rf"track $\chi^2$/ndf ({lab})", True)
    var(f"{t}_nhits", [tr + "n_hits_"], (lambda tr: lambda a: a[tr + "n_hits_"])(tr), 9, 7.5, 16.5, rf"track hits ({lab})")
    var(f"{t}_trk_time", [tr + "track_time_"], (lambda tr: lambda a: a[tr + "track_time_"])(tr), 50, -10, 10, rf"track time ({lab}) [ns]", True)
    var(f"{t}_y_at_ecal", [tr + "y_at_ecal_"], (lambda tr: lambda a: a[tr + "y_at_ecal_"])(tr), 60, -90, 90, rf"track $y$ at ECal ({lab}) [mm]")
    var(f"{t}_x_at_ecal", [tr + "x_at_ecal_"], (lambda tr: lambda a: a[tr + "x_at_ecal_"])(tr), 60, -300, 300, rf"track $x$ at ECal ({lab}) [mm]")
    var(f"{t}_clE", [cl + "energy_"], (lambda cl: lambda a: a[cl + "energy_"])(cl), 50, 0, 3.5, rf"cluster $E$ ({lab}) [GeV]")
    var(f"{t}_EoverP", [cl + "energy_", pre + "px_", pre + "py_", pre + "pz_"],
        (lambda cl, pre: lambda a: a[cl + "energy_"] / np.maximum(mag(a, pre), 1e-6))(cl, pre), 50, 0, 1.6, rf"$E/p$ ({lab})")
    var(f"{t}_cl_x", [cl + "x_"], (lambda cl: lambda a: a[cl + "x_"])(cl), 60, -300, 300, rf"cluster $x$ ({lab}) [mm]")
    var(f"{t}_cl_y", [cl + "y_"], (lambda cl: lambda a: a[cl + "y_"])(cl), 60, -90, 90, rf"cluster $y$ ({lab}) [mm]")
    var(f"{t}_L1_iso_sig", [f"{t}_L1_iso_significance"], (lambda t: lambda a: a[f"{t}_L1_iso_significance"])(t), 50, 0, 20, rf"L1 isolation significance ({lab})", True)
var("trk_dt", [ET + "track_time_", PT + "track_time_"], lambda a: a[ET + "track_time_"] - a[PT + "track_time_"], 50, -8, 8, r"$t_{e^-}-t_{e^+}$ (tracks) [ns]", True)
var("cl_dt", [EC + "time_", PC + "time_"], lambda a: a[EC + "time_"] - a[PC + "time_"], 50, -4, 4, r"$t_{e^-}-t_{e^+}$ (clusters) [ns]", True)
var("pos_cl_min_dr", ["pos_cl_min_dr"], lambda a: a["pos_cl_min_dr"], 50, 0, 50, "pos track-cluster min dr [mm]", True)


var("max_y0err", ["max_y0err"], lambda a: a["max_y0err"], 50, 0, 0.5, r"max $\sigma_{y_0}$ [mm]", True)

# default set, after examples/config.yaml; everything else via --vars
DEFAULT = ["vtx_mass", "psum", "psum_scalar", "p_asym", "opening_angle",
           "vtx_chi2", "vtx_x", "vtx_y", "vtx_z", "vtx_proj_sig", "min_y0", "max_y0err",
           "ele_p", "pos_p", "ele_tanlambda", "pos_tanlambda", "ele_phi0", "pos_phi0",
           "ele_d0", "pos_d0", "ele_z0", "pos_z0", "ele_chi2ndf", "pos_chi2ndf", "ele_nhits", "pos_nhits",
           "ele_clE", "pos_clE", "ele_EoverP", "pos_EoverP", "trk_dt", "cl_dt"]


def read(f, need):
    t = uproot.open(f)["preselection"]
    plain = [b for b in need if b not in ("vertex./vertex.pos_", "vertex./vertex.p_") and b in t]
    a = t.arrays(plain, library="np")
    if "vertex./vertex.pos_" in need:
        v = t["vertex./vertex.pos_"].array(library="ak")
        a["vtx_x"], a["vtx_y"], a["vtx_z"] = (np.asarray(v[c]) for c in ("fX", "fY", "fZ"))
    if "vertex./vertex.p_" in need:
        v = t["vertex./vertex.p_"].array(library="ak")
        a["vtx_p_x"], a["vtx_p_y"], a["vtx_p_z"] = (np.asarray(v[c]) for c in ("fX", "fY", "fZ"))
    return a


class Hists:
    def __init__(self, names):
        self.h = {n: np.zeros(V[n][2]) for n in names}
        self.e2 = {n: np.zeros(V[n][2]) for n in names}

    def fill(self, a, w, names, keep):
        for n in names:
            br, fn, nb, lo, hi, *_ = V[n]
            try:
                x = fn(a)
            except KeyError:
                continue
            b = np.linspace(lo, hi, nb + 1)
            ww = w[keep]
            h, _ = np.histogram(np.clip(x[keep], lo, hi - 1e-9 * (hi - lo)), b, weights=ww)  # overflow into edge bins
            e, _ = np.histogram(np.clip(x[keep], lo, hi - 1e-9 * (hi - lo)), b, weights=ww ** 2)
            self.h[n] += h
            self.e2[n] += e


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--psum-min", type=float, default=None)
    ap.add_argument("--wab-split", type=float, default=0.105)
    ap.add_argument("--vars", nargs="*", default=None, help="variables (default: curated set; 'all' for every defined one)")
    ap.add_argument("--out", default="plots/sliced_vs_nominal/data_mc_many")
    args = ap.parse_args()
    names = list(V) if args.vars == ["all"] else (args.vars or DEFAULT)
    tag = f"_psum{args.psum_min:g}" if args.psum_min else ""
    out = Path(args.out + tag)
    out.mkdir(parents=True, exist_ok=True)
    need = sorted({b for n in names for b in V[n][0]} | {"psum", "vertex./vertex.invM_", "run_number"})

    # data
    lumi_tab = read_lumi(LUMI_FILE)
    hd = Hists(names)
    runs = set()
    nd = 0
    for f in sorted(glob.glob(f"{DATA_DIR}/*.root")):
        a = read(f, need)
        keep = np.isin(a["run_number"], list(lumi_tab))
        if args.psum_min is not None:
            keep &= a["psum"] > args.psum_min
        runs |= set(np.unique(a["run_number"][keep]).tolist())
        nd += int(keep.sum())
        hd.fill(a, np.ones(len(keep)), names, keep)
    L = sum(lumi_tab[r] for r in runs)
    print(f"data: {nd} events, {len(runs)} runs, lumi {L:.4f} pb^-1", flush=True)

    sw = SliceWeights()
    H = {s: {p: Hists(names) for p in ("tritrig", "wab")} for s in ("old", "new")}
    for proc in ("tritrig", "wab"):
        sb = SLICE_BRANCH[proc]
        for f in sum([sorted(glob.glob(f"{BASE}/lhe_slices_3pt74_v1/displaced/{proc}_{p}/*.root")) for p in PIECES[proc]], []):
            a = read(f, need + [sb])
            w = np.nan_to_num(sw.weight(proc, a[sb])) * L
            keep = np.ones(len(w), bool) if args.psum_min is None else a["psum"] > args.psum_min
            if proc == "wab":
                keep &= a["vertex./vertex.invM_"] >= args.wab_split
            H["new"][proc].fill(a, w, names, keep)
        S = json.load(open(NOMINAL_SUMMARY[proc]))["summary"]
        wt = S["cross_section"] / (S["total_input_files"] * S["n_events_per_file"]) * L
        for f in sorted(glob.glob(f"{BASE}/nominal/displaced/{proc}/*.root")):
            a = read(f, need)
            w = np.full(len(a["psum"]), wt)
            keep = np.ones(len(w), bool) if args.psum_min is None else a["psum"] > args.psum_min
            H["old"][proc].fill(a, w, names, keep)
            if proc == "wab":
                H["new"][proc].fill(a, w, names, keep & (a["vertex./vertex.invM_"] < args.wab_split))
        print(f"filled {proc}", flush=True)

    rows = []
    with PdfPages(out / "all_variables.pdf") as pdf:
        for n in names:
            br, fn, nb, lo, hi, lab, logy = V[n]
            b = np.linspace(lo, hi, nb + 1)
            x = 0.5 * (b[1:] + b[:-1])
            d = hd.h[n]
            if d.sum() == 0:
                print(f"skip {n}: not in data")
                continue
            fig, axs = plt.subplots(3, 1, figsize=(7, 8.5), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1.1, 0.9]))
            axs[0].errorbar(x, d, np.sqrt(d), fmt="ko", ms=3, label=f"data ({L:.2f} pb$^{{-1}}$)")
            row = {"var": n}
            for s, c in (("old", "tab:blue"), ("new", "tab:red")):
                h = H[s]["tritrig"].h[n] + H[s]["wab"].h[n]
                e2 = H[s]["tritrig"].e2[n] + H[s]["wab"].e2[n]
                axs[0].stairs(h, b, color=c, lw=1.6, label=f"{s} MC")
                axs[0].stairs(H[s]["wab"].h[n], b, color=c, lw=1.0, ls="--", label=f"{s} WAB")
                ok = (h > 0) & (d > 0)
                r = np.where(ok, d / np.where(ok, h, 1), np.nan)
                er = np.where(ok, r * np.sqrt(1 / np.where(ok, d, 1) + e2 / np.where(ok, h, 1) ** 2), np.nan)
                # chi2 with both stat errors, after normalising MC to data (shape) and absolute
                sig2 = d + e2
                good = ok & (d >= 20)
                chi2_abs = float(np.sum(((d - h) ** 2 / sig2)[good]))
                hs = h * d[good].sum() / h[good].sum() if h[good].sum() > 0 else h
                chi2_shape = float(np.sum(((d - hs) ** 2 / (d + e2 * (d[good].sum() / h[good].sum()) ** 2))[good]))
                ndf = int(good.sum())
                row.update({f"{s}_integral": float(d.sum() / h.sum()), f"{s}_chi2ndf_abs": chi2_abs / max(ndf, 1),
                            f"{s}_chi2ndf_shape": chi2_shape / max(ndf - 1, 1), "ndf": ndf})
                axs[1].errorbar(x + (0.15 if s == "new" else -0.15) * (b[1] - b[0]), r, er, fmt="o", color=c, ms=3,
                                label=f"data/{s}: int {d.sum() / h.sum():.3f}, shape $\\chi^2$/ndf {row[f'{s}_chi2ndf_shape']:.1f}")
                axs[2].stairs(np.where(e2 > 0, h ** 2 / np.where(e2 > 0, e2, 1), 0), b, color=c, label=s)
            rows.append(row)
            axs[1].axhline(1, color="gray", lw=0.8)
            axs[1].set_ylim(0.5, 1.5)
            axs[1].grid(axis="y", alpha=0.3)
            axs[1].set_ylabel("data / MC")
            axs[1].legend(fontsize=7)
            axs[2].set_yscale("log")
            axs[2].set_ylabel(r"MC $N_{eff}$/bin")
            axs[2].legend(fontsize=7)
            axs[2].set_xlabel(lab + "  (under/overflow in edge bins)")
            axs[0].set_ylabel("Events / bin")
            axs[0].set_title(f"{n}: displaced pass5, 1% data" + (f", psum > {args.psum_min:g} GeV" if args.psum_min else ""), fontsize=10)
            axs[0].legend(fontsize=7)
            if logy:
                axs[0].set_yscale("log")
            fig.tight_layout()
            fig.savefig(out / f"{n}.pdf")
            pdf.savefig(fig)
            plt.close(fig)

    lines = [f"{'variable':22s} {'ndf':>4s} | {'int old':>7s} {'int new':>7s} | {'shape chi2/ndf old':>18s} {'new':>6s} | better"]
    for r in rows:
        better = "new" if r["new_chi2ndf_shape"] < r["old_chi2ndf_shape"] else "old"
        lines.append(f"{r['var']:22s} {r['ndf']:4d} | {r['old_integral']:7.3f} {r['new_integral']:7.3f} | "
                     f"{r['old_chi2ndf_shape']:18.1f} {r['new_chi2ndf_shape']:6.1f} | {better}")
    txt = "\n".join(lines)
    print(txt)
    (out / "summary.txt").write_text(f"lumi {L:.4f} pb^-1, {len(runs)} runs, {nd} data events\n" + txt + "\n")
    json.dump({"lumi_pb": L, "n_data": nd, "rows": rows}, open(out / "summary.json", "w"), indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
