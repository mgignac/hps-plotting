#!/usr/bin/env python3
"""Paired FSR study: tritrig (m50, nosym generator) and WAB (m200) generated with and without lepton
radiation (same LHE events, same SLIC/recon seeds), against the production sliced piece of the same slice.

Each sample is normalised to its selected cross-section, sum w = sigma * N_selected / N_generated [pb],
so both rate and shape changes show. Panels: distributions, rad/norad (paired: the events are shared, so
the Poisson errors shown overstate the uncertainty of this ratio), norad/production.
Inputs are PreselectAndCategorize2021 displaced pass5 outputs.
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lhe_slice_weights import SliceWeights  # noqa: E402
from data_mc_sliced_many import V, read  # noqa: E402

PRESEL = "/sdf/data/hps/physics2021/preselection/pass5/v1"
PAIRED = {  # process: (production piece, sigma_pb, N_gen) of the paired samples
    "tritrig": ("m50", 5.553e8, 100000),   # nosym generator, 10 x 10k LHE events, sigma = event-weighted LHE mean
    "wab": ("m200", 3.765e8, 100000),      # wab_3pt74_m200_272.lhe.gz, first 2 x 50k of 150k events
}
NAMES = ["psum", "psum_scalar", "ele_p", "pos_p", "p_asym", "vtx_mass", "opening_angle",
         "ele_clE", "pos_clE", "ele_EoverP", "pos_EoverP", "ele_tanlambda", "pos_tanlambda"]


def hist(files, w_per_event, names):
    need = sorted({b for n in names for b in V[n][0]} | {"psum"})
    H = {n: [0, 0] for n in names}
    nsel = 0
    for f in files:
        a = read(f, need)
        nsel += len(a["psum"])
        for n in names:
            _, fn, nb, lo, hi, *_ = V[n]
            b = np.linspace(lo, hi, nb + 1)
            x = np.clip(fn(a), lo, hi - 1e-9 * (hi - lo))
            H[n][0] = H[n][0] + np.histogram(x, b)[0] * w_per_event
            H[n][1] = H[n][1] + np.histogram(x, b)[0] * w_per_event ** 2
    return H, nsel


def ratio(a, ea2, b, eb2):
    ok = (a > 0) & (b > 0)
    r = np.where(ok, a / np.where(ok, b, 1), np.nan)
    er = np.where(ok, r * np.sqrt(ea2 / np.where(ok, a, 1) ** 2 + eb2 / np.where(ok, b, 1) ** 2), np.nan)
    return r, er


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="plots/radpair")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sw = SliceWeights()
    lines = []
    with PdfPages(out / "radpair_all.pdf") as pdf:
        for proc, (piece, sig, ngen) in PAIRED.items():
            pp = sw.pieces[(proc, piece)]
            prod_files = sorted(glob.glob(f"{PRESEL}/lhe_slices_3pt74_v1/displaced/{proc}_{piece}/*.root"))
            S = {}
            S["production"] = hist(prod_files, pp["sigma_pb"] / pp["N"], NAMES)
            for v in ("norad", "rad"):
                S[v] = hist([f"{PRESEL}/radpair/{v}/{proc}.root"], sig / ngen, NAMES)
            tot = {k: S[k][0]["psum"][0].sum() for k in S}
            lines.append(f"{proc} ({piece}): selected sigma [pb]  production {tot['production']:.4g} ({S['production'][1]} ev)  "
                         f"norad {tot['norad']:.4g} ({S['norad'][1]} ev)  rad {tot['rad']:.4g} ({S['rad'][1]} ev)  "
                         f"rad/norad {tot['rad'] / tot['norad']:.3f}  norad/production {tot['norad'] / tot['production']:.3f}")
            for n in NAMES:
                _, _, nb, lo, hi, lab, logy = V[n]
                b = np.linspace(lo, hi, nb + 1)
                x = 0.5 * (b[1:] + b[:-1])
                fig, axs = plt.subplots(3, 1, figsize=(7, 8.5), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1, 1]))
                for k, c in (("production", "k"), ("norad", "tab:blue"), ("rad", "tab:red")):
                    h, e2 = S[k][0][n]
                    axs[0].stairs(h, b, color=c, lw=1.6 if k != "production" else 1.2,
                                  label=f"{k} ({S[k][1]} sel. ev., {h.sum():.3g} pb)")
                r, er = ratio(*S["rad"][0][n], *S["norad"][0][n])
                axs[1].errorbar(x, r, er, fmt="o", color="tab:red", ms=3)
                rs = r * (S["norad"][0][n][0].sum() / S["rad"][0][n][0].sum())
                axs[1].plot(x, rs, "s", color="tab:orange", ms=3, mfc="none", label="shape only")
                axs[1].legend(fontsize=7)
                r2, er2 = ratio(*S["norad"][0][n], *S["production"][0][n])
                axs[2].errorbar(x, r2, er2, fmt="o", color="tab:blue", ms=3)
                for ax, yl in ((axs[1], "rad / norad"), (axs[2], "norad / prod.")):
                    ax.axhline(1, color="gray", lw=0.8)
                    ax.set_ylim(0.6, 1.4)
                    ax.grid(axis="y", alpha=0.3)
                    ax.set_ylabel(yl)
                axs[2].set_xlabel(lab)
                axs[0].set_ylabel("selected $\\sigma$ / bin [pb]")
                axs[0].set_title(f"{proc} {piece}: FSR paired study, displaced pass5 preselection", fontsize=9)
                axs[0].legend(fontsize=7)
                if logy:
                    axs[0].set_yscale("log")
                fig.tight_layout()
                pdf.savefig(fig)
                fig.savefig(out / f"{proc}_{n}.pdf")
                plt.close(fig)
    txt = "\n".join(lines)
    print(txt)
    (out / "summary.txt").write_text(txt + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
