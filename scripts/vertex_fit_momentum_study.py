#!/usr/bin/env python
"""Does the vertex fit shift the track momenta (and so the A' mass)?

For each A' sample and mass point, compares the daughter momenta after the
vertex fit (``ele_track_p`` / ``pos_track_p``, identical to the vertex daughters
``vertex.p1_/p2_``) with the momenta before it (``*_track_p_prefit``):

  * pair invariant mass from post-fit and from prefit momenta -> Gaussian-core
    mean minus the generated mass (parsed from the ``ap<M>MeV`` directory)
  * core shift (post - pre) / pre of |p| for e- and e+, and of the opening angle
  * where truth is usable (ele_truth_p and pos_truth_p non-zero, isRadEle == 1):
    core (reco - truth) / truth of |p| and mass, for both prefit and post-fit

"Core" values are the mean of an iterative Gaussian fit within +-1.5 sigma of
the peak (the same fitter as the overlay ``fit: gaussian`` option), so the
radiative low-momentum tail does not drag them.

Writes one summary figure (<outdir>/summary.pdf) and <outdir>/summary.json.

Usage:
  python scripts/vertex_fit_momentum_study.py \\
      --sample "unconstrained=/sdf/.../v16/ap_signal_smeared" \\
      --sample "target-constrained=/sdf/.../v16/ap_signal_prompt_smeared" \\
      -o plots/vertex_fit_momentum_study [--masses 120 160]
"""
import argparse
import glob
import json
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import uproot

from hpsplot.plotting.fit import _fit_gaussian_core
from hpsplot.plotting.style import add_hps_label, set_hps_style

ME = 0.000511
BRANCHES = ["ele_track_p.", "pos_track_p.", "ele_track_p_prefit.", "pos_track_p_prefit.",
            "ele_truth_p.", "pos_truth_p.", "isRadEle"]
COLORS = {"post": "#d62728", "pre": "#1f77b4"}
MARKERS = ["o", "s", "^", "D"]


def vec(arr, key):
    return np.stack([arr[key][c].to_numpy() for c in ("fX", "fY", "fZ")])


def norm(p):
    return np.linalg.norm(p, axis=0)


def pair_mass(p1, p2):
    e = np.sqrt((p1 ** 2).sum(0) + ME ** 2) + np.sqrt((p2 ** 2).sum(0) + ME ** 2)
    return np.sqrt(np.maximum(e ** 2 - ((p1 + p2) ** 2).sum(0), 0.0))


def opening_angle(p1, p2):
    return np.arccos(np.clip((p1 * p2).sum(0) / (norm(p1) * norm(p2)), -1.0, 1.0))


def core_mean(x, lo, hi, bins=400):
    """Gaussian-core mean (and its error) of x in [lo, hi]; nan if the fit fails."""
    x = x[np.isfinite(x)]
    counts, edges = np.histogram(x, bins=bins, range=(lo, hi))
    if counts.sum() < 100:
        return np.nan, np.nan
    centers = 0.5 * (edges[1:] + edges[:-1])
    err = np.sqrt(np.maximum(counts, 1.0))
    try:
        popt, pcov, _ = _fit_gaussian_core(centers, counts.astype(float), err, 1.5)
    except (RuntimeError, ValueError):
        return np.nan, np.nan
    return float(popt[1]), float(np.sqrt(pcov[1, 1]))


def mass_points(base):
    out = {}
    for d in glob.glob(str(Path(base) / "ap*MeV")):
        m = re.fullmatch(r"ap(\d+)MeV", Path(d).name)
        if m:
            out[int(m.group(1))] = d
    return dict(sorted(out.items()))


def load(directory):
    files = []
    for f in sorted(glob.glob(str(Path(directory) / "*.root"))):
        try:
            if "preselection" in [k.split(";")[0] for k in uproot.open(f).keys()]:
                files.append(f)
        except Exception:  # unreadable / unfinished file
            pass
    return uproot.concatenate([f + ":preselection" for f in files], BRANCHES), len(files)


def analyse(directory, mass_mev):
    arr, nfiles = load(directory)
    e_post, p_post = vec(arr, "ele_track_p."), vec(arr, "pos_track_p.")
    e_pre, p_pre = vec(arr, "ele_track_p_prefit."), vec(arr, "pos_track_p_prefit.")
    e_true, p_true = vec(arr, "ele_truth_p."), vec(arr, "pos_truth_p.")

    m = mass_mev
    m_post = 1000 * pair_mass(e_post, p_post)
    m_pre = 1000 * pair_mass(e_pre, p_pre)
    lo, hi = 0.5 * m, 1.5 * m

    res = {"n_candidates": int(len(m_post)), "n_files": nfiles}
    res["mass_bias_post"] = [v - m if i == 0 else v for i, v in enumerate(core_mean(m_post, lo, hi))]
    res["mass_bias_pre"] = [v - m if i == 0 else v for i, v in enumerate(core_mean(m_pre, lo, hi))]
    # What the vertex fit does to each candidate (percent)
    res["dp_fit_ele"] = core_mean(100 * (norm(e_post) - norm(e_pre)) / norm(e_pre), -5, 5)
    res["dp_fit_pos"] = core_mean(100 * (norm(p_post) - norm(p_pre)) / norm(p_pre), -5, 5)
    th_post, th_pre = opening_angle(e_post, p_post), opening_angle(e_pre, p_pre)
    res["dtheta_fit"] = core_mean(100 * (th_post - th_pre) / th_pre, -20, 20)

    # Truth comparison, only where the truth matching works
    good = (arr["isRadEle"].to_numpy() == 1) & (norm(e_true) > 0) & (norm(p_true) > 0)
    res["n_truth"] = int(good.sum())
    if good.sum() > 1000:
        m_true = 1000 * pair_mass(e_true[:, good], p_true[:, good])
        for tag, e, p, mm in (("pre", e_pre, p_pre, m_pre), ("post", e_post, p_post, m_post)):
            res[f"dp_truth_ele_{tag}"] = core_mean(
                100 * (norm(e[:, good]) - norm(e_true[:, good])) / norm(e_true[:, good]), -5, 5)
            res[f"dp_truth_pos_{tag}"] = core_mean(
                100 * (norm(p[:, good]) - norm(p_true[:, good])) / norm(p_true[:, good]), -5, 5)
            res[f"dm_truth_{tag}"] = core_mean(100 * (mm[good] - m_true) / m_true, -8, 8)
    return res


def plot(summary, outdir):
    labels = list(summary)
    has_truth = any("dp_truth_ele_pre" in r for s in summary.values() for r in s.values())
    npan = 4 if has_truth else 3
    fig, axes = plt.subplots(npan, 1, figsize=(8, 3.4 * npan), sharex=True)

    def series(label, key):
        pts = summary[label]
        ms = [m for m in pts if key in pts[m] and np.isfinite(pts[m][key][0])]
        return ms, [pts[m][key][0] for m in ms], [pts[m][key][1] for m in ms]

    for i, lab in enumerate(labels):
        mk = MARKERS[i % len(MARKERS)]
        for tag, name in (("post", "post-fit"), ("pre", "prefit")):
            ms, y, e = series(lab, f"mass_bias_{tag}")
            axes[0].errorbar(ms, y, yerr=e, fmt=mk + "-", color=COLORS[tag], markersize=5,
                             mfc="none" if tag == "pre" else COLORS[tag],
                             label=f"{lab}, {name}")
        for key, col, name in (("dp_fit_ele", "#2ca02c", "$e^-$"), ("dp_fit_pos", "#9467bd", "$e^+$")):
            ms, y, e = series(lab, key)
            axes[1].errorbar(ms, y, yerr=e, fmt=mk + "-", color=col, markersize=5,
                             label=f"{lab}, {name}")
        ms, y, e = series(lab, "dtheta_fit")
        axes[2].errorbar(ms, y, yerr=e, fmt=mk + "-", color="black", markersize=5, label=lab)
        if has_truth:
            for tag, name in (("pre", "prefit"), ("post", "post-fit")):
                for key, col, pname in (("dp_truth_ele", "#2ca02c", "$e^-$"),
                                        ("dp_truth_pos", "#9467bd", "$e^+$")):
                    ms, y, e = series(lab, f"{key}_{tag}")
                    if ms:
                        axes[3].errorbar(ms, y, yerr=e, fmt=mk + ("-" if tag == "post" else "--"),
                                         color=col, markersize=5,
                                         mfc="none" if tag == "pre" else col,
                                         label=f"{lab}, {pname} {name}")

    ylabels = [r"$\mu_{core}(m) - m_{A'}$ [MeV]",
               r"vertex fit: $\Delta|p|/|p|$ [%]",
               r"vertex fit: $\Delta\theta_{open}/\theta_{open}$ [%]",
               r"$(|p| - |p_{true}|)/|p_{true}|$ [%]"]
    for ax, yl in zip(axes, ylabels):
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_ylabel(yl, fontsize=12)
        ax.legend(fontsize=8, loc="best")
    axes[-1].set_xlabel("$m_{A'}$ [MeV]")
    add_hps_label(axes[0])
    fig.savefig(outdir / "summary.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", action="append", required=True,
                    help="label=base_dir containing ap<M>MeV subdirectories (repeatable)")
    ap.add_argument("--masses", type=int, nargs="*", help="restrict to these masses [MeV]")
    ap.add_argument("-o", "--outdir", default="plots/vertex_fit_momentum_study")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for spec in args.sample:
        label, base = spec.split("=", 1)
        summary[label] = {}
        for m, d in mass_points(base).items():
            if args.masses and m not in args.masses:
                continue
            r = analyse(d, m)
            summary[label][m] = r
            line = (f"{label:20s} m={m:4d}  N={r['n_candidates']:8d}  "
                    f"mu-m post {r['mass_bias_post'][0]:+6.2f} pre {r['mass_bias_pre'][0]:+6.2f} MeV  "
                    f"fit dp/p e- {r['dp_fit_ele'][0]:+.2f}% e+ {r['dp_fit_pos'][0]:+.2f}%  "
                    f"dtheta {r['dtheta_fit'][0]:+.2f}%")
            if "dp_truth_ele_pre" in r:
                line += (f"  | vs truth pre e- {r['dp_truth_ele_pre'][0]:+.2f}% "
                         f"e+ {r['dp_truth_pos_pre'][0]:+.2f}%")
            print(line, flush=True)

    set_hps_style()
    plot(summary, outdir)
    with open(outdir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved: {outdir / 'summary.pdf'}, {outdir / 'summary.json'}")


if __name__ == "__main__":
    main()
