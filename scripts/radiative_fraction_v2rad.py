#!/usr/bin/env python3
"""Radiative fraction and RAD kinematics with the v2rad mass-sliced samples (QED radiation), displaced pass5.

f_rad(m_vtx) = RAD(isRadEle) / (tritrig + WAB), all three stitched from the frozen snapshot
hpstr_files_v2rad_snapshot_20261206.csv (w(s) = 1 / sum_{lo_k <= s} L_k, s = truth gen_s_ee for tritrig and RAD,
where the RAD recoil is the status-3 mu-; gen_s_egamma for WAB). Also shown: RAD / tritrig only, and the earlier
curves (old nominal; v1: fixed tritrig, RAD/WAB sliced above 105 MeV) read from radiative_fraction[_psumX].json.

RAD kinematics: v2rad RAD vs v1 sliced RAD vs nominal recoil-fix RAD, normalised to cross-section, for the
radiative-pair (isRadEle) and all-RAD selections, inclusive and m_vtx > --mmin.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lhe_slice_weights import SliceWeights, SLICE_BRANCH, SLICE_LO  # noqa: E402
from compare_sliced_nominal import PIECES, BASE  # noqa: E402
from data_mc_sliced_many import V, read  # noqa: E402
from data_mc_v2rad import V2_CSV, V2_DIR, V2_PIECES  # noqa: E402
from radiative_fraction import RAD_SIGMA_PB, RAD_EVENTS_PER_FILE, RAD_INPUT_FILES  # noqa: E402

V2_PIECES = dict(V2_PIECES, rad=["central", "m100", "m200", "m300"])
KIN = ["psum", "ele_p", "pos_p", "vtx_mass", "p_asym", "opening_angle", "ele_tanlambda", "pos_tanlambda"]


def load(files, need, piece=None):
    """concatenated arrays; s < 0 replaced by the piece's lower edge"""
    parts = [read(f, need) for f in files]
    parts = [p for p in parts if len(p["psum"])]
    if not parts:
        return None
    a = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if piece is not None:
        for sb in ("gen_s_ee", "gen_s_egamma"):
            if sb in a:
                a[sb] = np.where(a[sb] < 0, SLICE_LO[piece], a[sb])
    return a


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--psum-min", type=float, default=None)
    ap.add_argument("--mmin", type=float, default=0.12)
    ap.add_argument("--bins", type=int, default=32)
    ap.add_argument("--min", type=float, default=0.03)
    ap.add_argument("--max", type=float, default=0.35)
    ap.add_argument("--ymax", type=float, default=0.16)
    ap.add_argument("--prev", default="plots/sliced_vs_nominal/displaced", help="directory of the earlier radiative_fraction json")
    ap.add_argument("--out", default="plots/v2rad/radiative_fraction")
    args = ap.parse_args()
    tag = f"_psum{args.psum_min:g}" if args.psum_min else ""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    need = sorted({b for n in KIN for b in V[n][0]} | {"psum", "vertex./vertex.invM_", "isRadEle"})
    keep = (lambda a: a["psum"] > args.psum_min) if args.psum_min else (lambda a: np.ones(len(a["psum"]), bool))
    sw2, sw1 = SliceWeights(manifest=V2_CSV), SliceWeights()
    lines = []

    # per-event arrays + weights [pb]
    S = {}
    for proc in ("tritrig", "wab", "rad"):
        sb = SLICE_BRANCH[proc]
        parts = []
        for p in V2_PIECES[proc]:
            files = sorted(glob.glob(f"{V2_DIR}/{proc}_{p}/*.root"))
            nexp = sw2.pieces[(proc, p)]["files"]
            if len(files) != nexp:
                lines.append(f"WARNING v2rad {proc}_{p}: {len(files)} preselected files, snapshot has {nexp}")
            a = load(files, need + [sb], p)
            if a is None:
                continue
            nlow = int(np.sum(a[sb] < SLICE_LO[p] - 1e-3))
            lines.append(f"v2rad {proc}_{p}: {len(files)} files, {len(a['psum'])} events, {nlow} with s below the piece edge, "
                         f"L = {sw2.pieces[(proc, p)]['L']:.4g}/pb")
            a["w"] = sw2.weight(proc, a[sb])
            parts.append(a)
        S[("v2rad", proc)] = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
        print(lines[-1], flush=True)
    # v1 sliced RAD and nominal recoil-fix RAD for the kinematics comparison
    parts = []
    for p in PIECES["rad"]:
        a = load(sorted(glob.glob(f"{BASE}/lhe_slices_3pt74_v1/displaced/rad_{p}/*.root")), need + ["gen_s_ee"])
        a["w"] = sw1.weight("rad", a["gen_s_ee"])
        parts.append(a)
    S[("v1", "rad")] = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    a = load(sorted(glob.glob(f"{BASE}/nominal/displaced/rad_recoil_fix/*.root")), need)
    a["w"] = np.full(len(a["psum"]), RAD_SIGMA_PB / (RAD_INPUT_FILES * RAD_EVENTS_PER_FILE))
    S[("nominal recoil-fix", "rad")] = a
    for k in S:
        a = S[k]
        m = keep(a) & np.isfinite(a["w"])
        S[k] = {kk: v[m] for kk, v in a.items()}

    # ---- radiative fraction
    b = np.linspace(args.min, args.max, args.bins + 1)
    x = 0.5 * (b[1:] + b[:-1])

    def h(key, sel=None):
        a = S[key]
        k = np.ones(len(a["w"]), bool) if sel is None else sel(a)
        m = a["vertex./vertex.invM_"][k]
        return np.histogram(m, b, weights=a["w"][k])[0], np.histogram(m, b, weights=a["w"][k] ** 2)[0]

    rad, rade = h(("v2rad", "rad"), lambda a: a["isRadEle"].astype(bool))
    radall = h(("v2rad", "rad"))[0]
    tt, tte = h(("v2rad", "tritrig"))
    wb, wbe = h(("v2rad", "wab"))

    def frac(n, ne, d, de):
        f = np.where(d > 0, n / np.where(d > 0, d, 1), np.nan)
        ef = f * np.sqrt(np.where(n > 0, ne / np.where(n > 0, n, 1) ** 2, 0) + de / np.where(d > 0, d, 1) ** 2)
        return f, ef

    f_tw, ef_tw = frac(rad, rade, tt + wb, tte + wbe)
    f_t, ef_t = frac(rad, rade, tt, tte)
    res = {"bins_GeV": b.tolist(), "psum_min": args.psum_min,
           "v2rad: RAD(isRadEle)/(tritrig+WAB)": dict(f=f_tw.tolist(), err=ef_tw.tolist(), integrated=float(rad.sum() / (tt + wb).sum())),
           "v2rad: RAD(isRadEle)/tritrig": dict(f=f_t.tolist(), err=ef_t.tolist(), integrated=float(rad.sum() / tt.sum())),
           "v2rad: isRadEle share of RAD": (rad / np.where(radall > 0, radall, np.nan)).tolist()}
    prev = {}
    pj = Path(args.prev) / f"radiative_fraction{tag}.json"
    if pj.exists():
        pr = json.load(open(pj))
        if np.allclose(pr["bins_GeV"], b):
            prev = pr["fractions"]
    fig, axs = plt.subplots(2, 1, figsize=(7.5, 7.5), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    ref = None
    for lab, c, mk in (("old: all nominal (analysis so far)", "k", "o"),
                       ("new: fixed tritrig all m; RAD, WAB sliced above 105 MeV", "tab:blue", "s")):
        if lab in prev:
            f, ef = np.array(prev[lab]["f"]), np.array(prev[lab]["err"])
            axs[0].errorbar(x, f, ef, fmt=mk, color=c, ms=4, mfc="none", label=("v1 " if c != "k" else "") + lab)
            if c == "k":
                ref = f
    axs[0].errorbar(x, f_tw, ef_tw, fmt="D", color="tab:red", ms=4, label="v2rad (QED rad.): RAD / (tritrig + WAB)")
    axs[0].errorbar(x + 0.002, f_t, ef_t, fmt="^", color="tab:orange", ms=4, mfc="none", label="v2rad: RAD / tritrig only")
    if ref is not None:
        for lab, c, mk in (("new: fixed tritrig all m; RAD, WAB sliced above 105 MeV", "tab:blue", "s"),):
            if lab in prev:
                axs[1].errorbar(x, np.array(prev[lab]["f"]) / ref, np.array(prev[lab]["err"]) / ref, fmt=mk, color=c, ms=4, mfc="none")
        axs[1].errorbar(x, f_tw / ref, ef_tw / ref, fmt="D", color="tab:red", ms=4)
    axs[1].axhline(1, color="gray", lw=0.8)
    axs[1].set_ylim(0.4, 1.6)
    axs[1].set_ylabel("ratio to old")
    axs[1].grid(axis="y", alpha=0.3)
    axs[1].set_xlabel(r"$m_{vtx}$ [GeV]")
    axs[0].set_ylim(0, args.ymax)
    axs[0].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.02))
    axs[0].yaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(0.005))
    axs[0].grid(axis="y", which="major", alpha=0.4)
    axs[0].grid(axis="y", which="minor", alpha=0.15)
    axs[0].set_ylabel(r"$f_{rad}$ (isRadEle)")
    axs[0].set_title("radiative fraction, displaced pass5" + (f", psum > {args.psum_min:g} GeV" if args.psum_min else ""), fontsize=10)
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"radiative_fraction_v2rad{tag}.pdf")
    plt.close(fig)
    json.dump(res, open(out / f"radiative_fraction_v2rad{tag}.json", "w"), indent=1)
    lines.append(f"f_rad v2rad (isRadEle)/(tritrig+WAB) integrated {res['v2rad: RAD(isRadEle)/(tritrig+WAB)']['integrated']:.4f}; "
                 f"/tritrig {res['v2rad: RAD(isRadEle)/tritrig']['integrated']:.4f}")
    lines.append("m_vtx [MeV]     " + " ".join(f"{1e3 * v:6.0f}" for v in x))
    lines.append("v2rad /(tt+wab) " + " ".join(f"{v:6.3f}" for v in f_tw))
    lines.append("  error         " + " ".join(f"{v:6.3f}" for v in ef_tw))
    lines.append("v2rad /tt       " + " ".join(f"{v:6.3f}" for v in f_t))
    for lab in prev:
        lines.append(f"{lab[:15]:15s} " + " ".join(f"{v:6.3f}" for v in prev[lab]["f"]))

    # ---- RAD kinematics
    sets = [("nominal recoil-fix", "tab:gray"), ("v1", "tab:blue"), ("v2rad", "tab:red")]
    regions = {"incl": -1.0, f"m{1e3 * args.mmin:.0f}": args.mmin}
    with PdfPages(out / f"rad_kinematics{tag}.pdf") as pdf:
        for reg, mmin in regions.items():
            for selname, selfn in (("isRadEle", lambda a: a["isRadEle"].astype(bool)), ("all RAD", lambda a: np.ones(len(a["w"]), bool))):
                tots = {}
                for n in KIN:
                    _, fn, nb, lo, hi, lab, logy = V[n]
                    bb = np.linspace(lo, hi, nb + 1)
                    xx = 0.5 * (bb[1:] + bb[:-1])
                    fig, axs = plt.subplots(3, 1, figsize=(7, 8.5), sharex=True, gridspec_kw=dict(height_ratios=[2, 1, 1]))
                    H = {}
                    for name, c in sets:
                        a = S[(name, "rad")]
                        k = selfn(a) & (a["vertex./vertex.invM_"] > mmin)
                        v = np.clip(fn(a)[k], lo, hi - 1e-9 * (hi - lo))
                        hh = np.histogram(v, bb, weights=a["w"][k])[0]
                        ee = np.histogram(v, bb, weights=a["w"][k] ** 2)[0]
                        H[name] = (hh, ee)
                        tots[name] = hh.sum()
                        axs[0].stairs(hh, bb, color=c, lw=1.5, label=f"{name} ({hh.sum():.3g} pb, $N_{{eff}}$ {hh.sum() ** 2 / max(ee.sum(), 1e-30):.0f})")
                    hv, ev = H["v2rad"]
                    for name, c in sets[:2]:
                        hr, er_ = H[name]
                        ok = (hv > 0) & (hr > 0)
                        r = np.where(ok, hv / np.where(ok, hr, 1), np.nan)
                        e = np.where(ok, r * np.sqrt(ev / np.where(ok, hv, 1) ** 2 + er_ / np.where(ok, hr, 1) ** 2), np.nan)
                        axs[1].errorbar(xx, r, e, fmt="o", color=c, ms=3, label=f"v2rad / {name}")
                        sc = hr.sum() / hv.sum() if hv.sum() > 0 else np.nan
                        axs[2].errorbar(xx, r * sc, e * sc, fmt="o", color=c, ms=3)
                    for ax, yl in ((axs[1], "v2rad / X (rate)"), (axs[2], "v2rad / X (shape)")):
                        ax.axhline(1, color="gray", lw=0.8)
                        ax.set_ylim(0.5, 1.5)
                        ax.grid(axis="y", alpha=0.3)
                        ax.set_ylabel(yl)
                    axs[1].legend(fontsize=7)
                    axs[2].set_xlabel(lab)
                    axs[0].set_ylabel(r"selected $\sigma$ / bin [pb]")
                    axs[0].set_title(f"RAD {selname}, {reg}" + (f", psum > {args.psum_min:g}" if args.psum_min else "") + ": v2rad vs earlier RAD", fontsize=9)
                    axs[0].legend(fontsize=7)
                    if logy:
                        axs[0].set_yscale("log")
                    fig.tight_layout()
                    pdf.savefig(fig)
                    fig.savefig(out / f"rad_{reg}_{selname.replace(' ', '')}_{n}{tag}.pdf")
                    plt.close(fig)
                lines.append(f"RAD {selname:8s} {reg:5s}: selected sigma [pb] " + ", ".join(f"{k} {v:.4g}" for k, v in tots.items())
                             + f"  (v2rad/v1 {tots['v2rad'] / tots['v1']:.3f}, v2rad/nominal {tots['v2rad'] / tots['nominal recoil-fix']:.3f})")
    txt = "\n".join(lines)
    print(txt)
    (out / f"summary{tag}.txt").write_text(txt + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
