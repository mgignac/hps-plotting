#!/usr/bin/env python3
"""Reweight the bottom-half (tanLambda < 0) track angles in MC to data and see what it does to everything else.

Per-track weight r_t(tanL) = (data(tanL)/D) / (MC(tanL)/M) for bottom tracks (D, M = totals over both halves),
1 for top tracks; event weight = r_ele(tanL_ele) * r_pos(tanL_pos). Iterated (--iter) because the e- and e+
weights change each other's distributions. Bins with < --min-data data events or outside [--clip] keep the
clipped value. Done separately for the old (nominal tritrig + WAB) and new (sliced tritrig + hybrid WAB) MC.
Output: before/after data/MC for the curated variable set and a chi2 summary.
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
from lhe_slice_weights import SliceWeights, SLICE_BRANCH  # noqa: E402
from compare_sliced_nominal import NOMINAL_SUMMARY, PIECES, BASE  # noqa: E402
from dump_tc_mass_json import read_lumi, LUMI_FILE  # noqa: E402
from data_mc_sliced_many import V, read, DATA_DIR, DEFAULT  # noqa: E402

TL = {"ele": "ele_tanlambda", "pos": "pos_tanlambda"}


def bins(n):
    _, _, nb, lo, hi, *_ = V[n]
    return np.linspace(lo, hi, nb + 1)


def val(n, a):
    _, fn, nb, lo, hi, *_ = V[n]
    return np.clip(fn(a), lo, hi - 1e-9 * (hi - lo))


def mc_arrays(files, need, wfun, keepfun, names):
    """per-event values of each variable and the base weight, concatenated over files"""
    cols = {n: [] for n in names}
    ws = []
    for f in files:
        a = read(f, need)
        w = wfun(a)
        k = keepfun(a)
        for n in names:
            cols[n].append(val(n, a)[k])
        ws.append(w[k])
    return {n: np.concatenate(v) for n, v in cols.items()}, np.concatenate(ws)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iter", type=int, default=4)
    ap.add_argument("--min-data", type=float, default=200)
    ap.add_argument("--clip", type=float, nargs=2, default=(0.33, 3.0))
    ap.add_argument("--wab-split", type=float, default=0.105)
    ap.add_argument("--out", default="plots/sliced_vs_nominal/reweight_tanlambda")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = list(dict.fromkeys(DEFAULT + list(TL.values())))
    need = sorted({b for n in names for b in V[n][0]} | {"psum", "vertex./vertex.invM_", "run_number"})

    # data histograms
    lumi_tab = read_lumi(LUMI_FILE)
    D = {n: np.zeros(len(bins(n)) - 1) for n in names}
    runs = set()
    for f in sorted(glob.glob(f"{DATA_DIR}/*.root")):
        a = read(f, need)
        k = np.isin(a["run_number"], list(lumi_tab))
        runs |= set(np.unique(a["run_number"][k]).tolist())
        for n in names:
            D[n] += np.histogram(val(n, a)[k], bins(n))[0]
    L = sum(lumi_tab[r] for r in runs)
    print(f"data lumi {L:.4f}", flush=True)

    sw = SliceWeights()
    mcs = {}
    for version in ("old", "new"):
        parts = []
        for proc in ("tritrig", "wab"):
            S = json.load(open(NOMINAL_SUMMARY[proc]))["summary"]
            wnom = S["cross_section"] / (S["total_input_files"] * S["n_events_per_file"]) * L
            nom_files = sorted(glob.glob(f"{BASE}/nominal/displaced/{proc}/*.root"))
            sl_files = sum([sorted(glob.glob(f"{BASE}/lhe_slices_3pt74_v1/displaced/{proc}_{p}/*.root")) for p in PIECES[proc]], [])
            sb = SLICE_BRANCH[proc]
            allk = lambda a: np.ones(len(a["psum"]), bool)  # noqa: E731
            if version == "old":
                parts.append(mc_arrays(nom_files, need, lambda a: np.full(len(a["psum"]), wnom), allk, names))
            elif proc == "tritrig":
                parts.append(mc_arrays(sl_files, need + [sb], lambda a: np.nan_to_num(sw.weight(proc, a[sb])) * L, allk, names))
            else:
                parts.append(mc_arrays(sl_files, need + [sb], lambda a: np.nan_to_num(sw.weight(proc, a[sb])) * L,
                                       lambda a: a["vertex./vertex.invM_"] >= args.wab_split, names))
                parts.append(mc_arrays(nom_files, need, lambda a: np.full(len(a["psum"]), wnom),
                                       lambda a: a["vertex./vertex.invM_"] < args.wab_split, names))
        vals = {n: np.concatenate([p[0][n] for p in parts]) for n in names}
        w0 = np.concatenate([p[1] for p in parts])
        mcs[version] = (vals, w0)
        print(f"loaded {version} MC: {len(w0)} events", flush=True)

    summary = {}
    with PdfPages(out / "reweight_tanlambda.pdf") as pdf:
        for version, (vals, w0) in mcs.items():
            b_tl = bins(TL["ele"])
            factors = {t: np.ones(len(b_tl) - 1) for t in TL}
            idx = {t: np.clip(np.digitize(vals[TL[t]], b_tl) - 1, 0, len(b_tl) - 2) for t in TL}
            bottom = 0.5 * (b_tl[1:] + b_tl[:-1]) < 0
            w = w0.copy()
            for it in range(args.iter):
                for t in TL:
                    m = np.histogram(vals[TL[t]], b_tl, weights=w)[0]
                    d = D[TL[t]]
                    r = np.where((m > 0) & (d >= args.min_data), (d / d.sum()) / np.where(m > 0, m / m.sum(), 1), 1.0)
                    r = np.clip(np.where(bottom, r, 1.0), *args.clip)
                    factors[t] *= r
                    w = w0 * factors["ele"][idx["ele"]] * factors["pos"][idx["pos"]]
                print(f"{version} iteration {it + 1}: max |r-1| ele {np.max(np.abs(factors['ele'] - 1)):.3f}")
            # page: the weights
            fig, ax = plt.subplots(figsize=(7, 4))
            xc = 0.5 * (b_tl[1:] + b_tl[:-1])
            for t, c in (("ele", "tab:blue"), ("pos", "tab:red")):
                ax.plot(xc, factors[t], "o-", color=c, ms=3, label=f"{t} bottom weight")
            ax.axhline(1, color="gray", lw=0.8)
            ax.set_xlabel(r"$\tan\lambda$")
            ax.set_ylabel("weight")
            ax.set_title(f"{version} MC: bottom tanλ weights", fontsize=10)
            ax.legend()
            ax.grid(alpha=0.3)
            fig.tight_layout()
            pdf.savefig(fig)
            fig.savefig(out / f"weights_{version}.pdf")
            plt.close(fig)
            summary[version] = {"tanl_edges": b_tl.tolist(), "w_ele": factors["ele"].tolist(), "w_pos": factors["pos"].tolist(), "vars": {}}

            for n in names:
                b = bins(n)
                x = 0.5 * (b[1:] + b[:-1])
                d = D[n]
                fig, axs = plt.subplots(2, 1, figsize=(7, 6.5), sharex=True, gridspec_kw=dict(height_ratios=[2, 1.2]))
                axs[0].errorbar(x, d, np.sqrt(d), fmt="ko", ms=3, label="data")
                row = {}
                for tag, ww, c in (("before", w0, "tab:blue"), ("after", w, "tab:red")):
                    h = np.histogram(vals[n], b, weights=ww)[0]
                    e2 = np.histogram(vals[n], b, weights=ww ** 2)[0]
                    s = d.sum() / h.sum()
                    good = (d >= 20) & (h > 0)
                    chi2 = np.sum(((d - s * h) ** 2 / (d + s * s * e2))[good]) / max(good.sum() - 1, 1)
                    row[tag] = {"chi2ndf_shape": float(chi2), "integral": float(d.sum() / h.sum())}
                    axs[0].stairs(h, b, color=c, lw=1.5, label=f"MC {tag} (shape $\\chi^2$/ndf {chi2:.1f})")
                    ok = (h > 0) & (d > 0)
                    r = np.where(ok, d / np.where(ok, h, 1), np.nan)
                    er = np.where(ok, r * np.sqrt(1 / np.where(ok, d, 1) + e2 / np.where(ok, h, 1) ** 2), np.nan)
                    axs[1].errorbar(x + (0.15 if tag == "after" else -0.15) * (b[1] - b[0]), r, er, fmt="o", color=c, ms=3)
                summary[version]["vars"][n] = row
                axs[1].axhline(1, color="gray", lw=0.8)
                axs[1].set_ylim(0.5, 1.5)
                axs[1].grid(axis="y", alpha=0.3)
                axs[1].set_ylabel("data / MC")
                axs[1].set_xlabel(V[n][5])
                axs[0].set_title(f"{n}: {version} MC, before/after bottom-tanλ reweighting", fontsize=9)
                axs[0].legend(fontsize=7)
                if V[n][6]:
                    axs[0].set_yscale("log")
                fig.tight_layout()
                pdf.savefig(fig)
                fig.savefig(out / f"{version}_{n}.pdf")
                plt.close(fig)

    lines = [f"{'variable':18s} | {'old before':>10s} {'after':>7s} | {'new before':>10s} {'after':>7s}   (shape chi2/ndf)"]
    for n in names:
        o, nw = summary["old"]["vars"][n], summary["new"]["vars"][n]
        lines.append(f"{n:18s} | {o['before']['chi2ndf_shape']:10.1f} {o['after']['chi2ndf_shape']:7.1f} | "
                     f"{nw['before']['chi2ndf_shape']:10.1f} {nw['after']['chi2ndf_shape']:7.1f}")
    txt = "\n".join(lines)
    print(txt)
    (out / "summary.txt").write_text(txt + "\n")
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
