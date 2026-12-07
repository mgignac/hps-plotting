#!/usr/bin/env python3
"""FSR paired study, tritrig m50 (nosym): rad vs norad shapes from the recon ntuples (radpair_extract.py output).

The rad SLIC file tritrig_m50_nosym_3 was simulated with an empty field map (job 104: field range 0 0 0) and
contributes almost no triggered events, so events from LHE file 3 (tagged by matching pre-FSR lepton energies,
*_isf3.npy) are dropped from both versions.
Reco: per event the highest-psum unconstrained KF V0 with e+ p > 0.4, 0.2 < e- p < 2.9, psum < 4.0 GeV.
Truth: pre-FSR (GenStatus 3) vs post-FSR (GenStatus 1) lepton energies, FSR photon energy.
Paired: events matched across versions by their pre-FSR leptons; SLIC/readout randomness diverges after the
first differing event, so the per-event reco difference includes resolution and pairing noise.
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

D = "/sdf/data/hps/physics2021/preselection/pass5/v1/radpair/truth"
VARS = {"psum": (np.linspace(1.0, 4.0, 21), r"reco $p_{sum}$ [GeV]"),
        "ele_p": (np.linspace(0.2, 3.0, 15), r"reco $p_{e^-}$ [GeV]"),
        "pos_p": (np.linspace(0.4, 3.0, 14), r"reco $p_{e^+}$ [GeV]")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="plots/radpair")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    A = {}
    for v in ("norad", "rad"):
        a = np.load(f"{D}/{v}_tritrig.npy")
        A[v] = a[~np.load(f"{D}/{v}_tritrig_isf3.npy")]
    N, R = A["norad"], A["rad"]
    sel = {v: np.isfinite(A[v]["psum"]) for v in A}
    lines = [f"tritrig m50, LHE files 0-2,4-9: triggered norad {len(N)} rad {len(R)} (rad/norad {len(R) / len(N):.3f}); "
             f"loose V0 norad {sel['norad'].sum()} rad {sel['rad'].sum()} (rad/norad {sel['rad'].sum() / sel['norad'].sum():.3f})"]
    for v in A:
        a = A[v][sel[v]]
        lines.append(f"  {v:5s}: mean psum {a['psum'].mean():.4f}+-{a['psum'].std() / np.sqrt(len(a)):.4f}  "
                     f"ele_p {a['ele_p'].mean():.4f}  pos_p {a['pos_p'].mean():.4f}  "
                     f"frac psum>3.4 {np.mean(a['psum'] > 3.4):.4f}  frac psum>3.6 {np.mean(a['psum'] > 3.6):.4f}")
    ok = (R["E3p"] > 0) & (R["E3m"] > 0)
    r = R[ok]
    lines.append(f"  truth (rad, triggered): mean FSR photon E {1e3 * r['Egam'].mean():.1f} MeV; e+ loss {1e3 * np.mean(r['E3p'] - r['E1p']):.1f} MeV, "
                 f"e- (both) loss {1e3 * np.mean(r['E3m'] - r['E1m']):.1f} MeV; events with >50 MeV radiated {np.mean(r['Egam'] > 0.05):.3f}")
    # paired
    nk = {k: i for i, k in enumerate(N["key"])}
    pr = np.array([(nk[k], j) for j, k in enumerate(R["key"]) if k in nk])
    i1, i2 = pr[:, 0], pr[:, 1]
    both = np.isfinite(N["psum"][i1]) & np.isfinite(R["psum"][i2])
    for k in VARS:
        d = R[k][i2][both] - N[k][i1][both]
        lines.append(f"  paired d{k} (rad-norad, {both.sum()} events): median {1e3 * np.median(d):+.1f} MeV, "
                     f"trimmed mean(|d|<0.3) {1e3 * d[np.abs(d) < 0.3].mean():+.1f} MeV")
    txt = "\n".join(lines)
    print(txt)
    (out / "shapes_summary.txt").write_text(txt + "\n")

    with PdfPages(out / "tritrig_shapes_nofile3.pdf") as pdf:
        for k, (b, lab) in VARS.items():
            x = 0.5 * (b[1:] + b[:-1])
            h = {v: np.histogram(np.clip(A[v][k][sel[v]], b[0], b[-1] - 1e-6), b)[0].astype(float) for v in A}
            fig, axs = plt.subplots(2, 1, figsize=(7, 6.5), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
            for v, c in (("norad", "tab:blue"), ("rad", "tab:red")):
                axs[0].stairs(h[v] / h[v].sum(), b, color=c, lw=1.6, label=f"{v} ({int(h[v].sum())} events)")
            s = (h["rad"] / h["rad"].sum()) / np.where(h["norad"] > 0, h["norad"] / h["norad"].sum(), np.nan)
            es = s * np.sqrt(1 / np.maximum(h["rad"], 1) + 1 / np.maximum(h["norad"], 1))
            axs[1].errorbar(x, s, es, fmt="o", color="tab:red", ms=3)
            axs[1].axhline(1, color="gray", lw=0.8)
            axs[1].set_ylim(0.7, 1.3)
            axs[1].grid(axis="y", alpha=0.3)
            axs[1].set_ylabel("rad / norad (shape)")
            axs[1].set_xlabel(lab)
            axs[0].set_ylabel("unit normalised")
            axs[0].set_title("tritrig m50 FSR pair, loose V0, LHE file 3 excluded (field-off rad SLIC)", fontsize=9)
            axs[0].legend(fontsize=8)
            fig.tight_layout()
            pdf.savefig(fig)
            fig.savefig(out / f"tritrig_shape_nofile3_{k}.pdf")
            plt.close(fig)
        # truth energy loss spectra
        fig, ax = plt.subplots(figsize=(7, 4.5))
        bl = np.linspace(0, 0.5, 26)
        for q, lab_, c in (((r["E3p"] - r["E1p"]) / r["E3p"], "e+", "tab:red"), ((r["E3m"] - r["E1m"]) / r["E3m"], "e- (sum of both)", "tab:blue")):
            ax.hist(np.clip(q, 0, 0.499), bl, histtype="step", color=c, lw=1.5, label=f"{lab_}: frac >5% {np.mean(q > 0.05):.3f}")
        ax.set_yscale("log")
        ax.set_xlabel("fractional energy radiated (truth, pre- minus post-FSR)")
        ax.set_title("tritrig m50 rad: FSR energy loss per lepton species (triggered events)", fontsize=9)
        ax.legend()
        fig.tight_layout()
        pdf.savefig(fig)
        fig.savefig(out / "tritrig_truth_fsr_loss.pdf")
        plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
