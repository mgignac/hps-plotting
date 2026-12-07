#!/usr/bin/env python
"""Inclusive FEE momentum resolution vs SVT hit_pattern category (3.74 GeV, v4).

Ranks the hit_pattern values by data population, takes the TOP N (default 10),
groups everything else into a single "other" bin, and for each category fits the
FEE momentum in data and MC (reusing the package's iterative Gaussian fit) to
report sigma/mu.  Produces one summary figure: resolution (y) vs hit_pattern
category (x), data and MC overlaid, with the derived relative smearing.

hit_pattern bit map: bit b -> layer b//2+1, sensor A (b even) / B (b odd);
full = 16383; bit 8 (L5 sensor A) is the known-inefficient sensor.

Run (3.74 GeV, default):  python examples/hitpattern_resolution_summary.py
Run (1.92 GeV):           python examples/hitpattern_resolution_summary.py \
                              --data-dir /sdf/data/hps/physics2021/fee_ana/v4/1p92/data \
                              --mc-dir   /sdf/data/hps/physics2021/fee_ana/v4/1p92/beam \
                              --beam 1.92 --pmin 0.5 --pmax 3.0 --fit 1.2 2.6 \
                              --out-dir plots/track_smearing_hitpattern_summary_1p92
"""
import argparse, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hpsplot.plotting.smearing import _iterative_gauss_fit
from hpsplot.plotting.style import set_hps_style, add_hps_label

TREE = "tracks"
SIGMA_RANGE = 1.5
# Momentum-fit configuration -- set from argparse in main().
NBINS, PMIN, PMAX = 120, 2.0, 6.0
FIT_RANGE = (2.2, 5.2)
BEAM = 3.74

def load(directory, coll="track"):
    """Load hit_pattern + FEE momentum from a track collection.

    coll selects the split-branch prefix, e.g. "track" (raw) or "track_corr"
    (scale-corrected, v5+).  Momentum and chi2 are read from that collection;
    hit_pattern is a flat top-level branch shared by all collections.
    """
    import uproot
    px_b = f"{coll}./{coll}.px_"
    py_b = f"{coll}./{coll}.py_"
    pz_b = f"{coll}./{coll}.pz_"
    chi2_b = f"{coll}./{coll}.chi2_"
    br = ["hit_pattern", px_b, py_b, pz_b, chi2_b]
    files = sorted(glob.glob(directory + "/*.root"))
    hp, p = [], []
    for fn in files:
        a = uproot.open(fn)[TREE].arrays(br, library="np")
        chi2 = a[chi2_b]
        mom = np.sqrt(a[px_b] ** 2 + a[py_b] ** 2 + a[pz_b] ** 2)
        good = chi2 > 0
        hp.append(a["hit_pattern"][good].astype(np.int64))
        p.append(mom[good])
    return np.concatenate(hp), np.concatenate(p)


def decode(pattern):
    """Human label for a 14-bit hit_pattern (missing sensors vs full=16383)."""
    if pattern == 16383:
        return "full (14/14)"
    missing = [b for b in range(14) if not (pattern >> b) & 1]
    nh = bin(pattern & 0x3FFF).count("1")
    tags = [f"L{b // 2 + 1}{'A' if b % 2 == 0 else 'B'}" for b in missing]
    return f"{nh}h: -" + ",".join(tags)


def fit_sigma_over_mu(p_values):
    """Return (sigma/mu, rel_err, mu, mu_err, sigma, n) for a momentum array, or None."""
    if len(p_values) < 20:
        return None
    contents, edges = np.histogram(p_values, bins=NBINS, range=(PMIN, PMAX))
    centers = 0.5 * (edges[:-1] + edges[1:])
    errors = np.sqrt(contents.astype(float))
    res = _iterative_gauss_fit(centers, contents.astype(float), errors,
                               sigma_range=SIGMA_RANGE, fit_range=FIT_RANGE)
    if res is None:
        return None
    mu, sigma, mu_err, sigma_err = res
    if mu <= 0:
        return None
    rel = sigma / mu
    rel_err = rel * np.sqrt((sigma_err / sigma) ** 2 + (mu_err / mu) ** 2)
    return rel, rel_err, mu, mu_err, sigma, len(p_values)


def main():
    import os
    global NBINS, PMIN, PMAX, FIT_RANGE, BEAM
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/sdf/data/hps/physics2021/fee_ana/v4/3p74/data")
    ap.add_argument("--mc-dir",   default="/sdf/data/hps/physics2021/fee_ana/v4/3p74/beam")
    ap.add_argument("--out-dir",  default="plots/track_smearing_hitpattern_summary")
    ap.add_argument("--beam", type=float, default=3.74)
    ap.add_argument("--pmin", type=float, default=2.0)
    ap.add_argument("--pmax", type=float, default=6.0)
    ap.add_argument("--fit", type=float, nargs=2, default=[2.2, 5.2],
                    metavar=("LO", "HI"))
    ap.add_argument("--nbins", type=int, default=120)
    ap.add_argument("--topn", type=int, default=10)
    ap.add_argument("--data-coll", default="track",
                    help="track collection prefix for DATA (e.g. track_corr for "
                         "the v5 scale-corrected branch); MC always uses 'track'")
    ap.add_argument("--mc-coll", default="track",
                    help="track collection prefix for MC")
    args = ap.parse_args()

    DATA_DIR, MC_DIR, OUT_DIR = args.data_dir, args.mc_dir, args.out_dir
    NBINS, PMIN, PMAX = args.nbins, args.pmin, args.pmax
    FIT_RANGE, BEAM = (args.fit[0], args.fit[1]), args.beam
    TOPN = args.topn
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Loading data ... (collection: {args.data_coll})")
    hp_d, p_d = load(DATA_DIR, args.data_coll)
    print(f"  data tracks: {len(hp_d)}")
    print(f"Loading MC ... (collection: {args.mc_coll})")
    hp_m, p_m = load(MC_DIR, args.mc_coll)
    print(f"  MC tracks:   {len(hp_m)}")

    vals, cnts = np.unique(hp_d, return_counts=True)
    order = np.argsort(cnts)[::-1]
    top = vals[order[:TOPN]]
    print(f"Top {TOPN} data patterns:")
    for v in top:
        print(f"  {int(v):5d}  {int(v):014b}  {decode(int(v)):22s}  n={int(cnts[vals == v][0])}")

    cats = [("pattern", int(v)) for v in top] + [("other", None)]
    labels, pats = [], []
    sd, sd_e, sm, sm_e, smear = [], [], [], [], []
    md, md_e, mm, mm_e, nd = [], [], [], [], []
    top_set = set(int(v) for v in top)
    for kind, v in cats:
        if kind == "pattern":
            dsel = hp_d == v
            msel = hp_m == v
            lab = decode(v)
        else:
            dsel = ~np.isin(hp_d, list(top_set))
            msel = ~np.isin(hp_m, list(top_set))
            lab = "other"
        fd = fit_sigma_over_mu(p_d[dsel])
        fm = fit_sigma_over_mu(p_m[msel])
        if fd is None or fm is None:
            print(f"  skip {lab}: fit failed (nd={dsel.sum()}, nm={msel.sum()})")
            continue
        labels.append(lab)
        pats.append(v)  # int hit_pattern, or None for the catch-all "other"
        sd.append(fd[0]); sd_e.append(fd[1])
        sm.append(fm[0]); sm_e.append(fm[1])
        md.append(fd[2]); md_e.append(fd[3])
        mm.append(fm[2]); mm_e.append(fm[3])
        nd.append(fd[5])
        # relative smearing sqrt((sd/mu)^2 - (sm/mu)^2)  (inputs already relative)
        s2 = fd[0] ** 2 - fm[0] ** 2
        smear.append(np.sqrt(s2) if s2 > 0 else 0.0)
        print(f"  {lab:22s} mu_d={fd[2]:.4f}  mu_mc={fm[2]:.4f}  "
              f"sd/mu={fd[0]:.4f}  sm/mu={fm[0]:.4f}  smear={smear[-1]:.4f}  nd={fd[5]}")

    set_hps_style()
    x = np.arange(len(labels))

    def _xaxis(ax):
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
        ax.set_xlabel("SVT hit pattern category (ranked by data population)")
        ax.grid(axis="y", alpha=0.3)
        for xi, n in zip(x, nd):
            ax.annotate(f"{n}", (xi, ax.get_ylim()[0]), ha="center", va="bottom",
                        fontsize=6, color="grey", rotation=90)

    # ---- width / resolution plot ----
    fig, ax = plt.subplots(figsize=(max(9, 0.9 * len(labels) + 3), 5.2))
    ax.errorbar(x - 0.06, sd, yerr=sd_e, fmt="o", color="black",
                label=r"Data  $\sigma_p/\langle p\rangle$", capsize=3, ms=6)
    ax.errorbar(x + 0.06, sm, yerr=sm_e, fmt="s", color="#3498db",
                label=r"MC  $\sigma_p/\langle p\rangle$", capsize=3, ms=6, mfc="none")
    ax.plot(x, smear, "^", color="#e74c3c",
            label=r"Rel. smearing $\sqrt{\sigma_D^2-\sigma_{MC}^2}$", ms=6)
    ax.set_ylabel(r"Rel. momentum resolution $\sigma_p/\langle p\rangle$")
    ax.set_ylim(0, max(max(sd), max(sm)) * 1.25)
    add_hps_label(ax)
    _xaxis(ax)
    ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(0.02, 0.88))
    fig.tight_layout()
    out = f"{OUT_DIR}/resolution_vs_hitpattern_top{TOPN}.pdf"
    fig.savefig(out); fig.savefig(out.replace(".pdf", ".png"), dpi=140)
    print("Saved:", out)

    # ---- mean / scale plot ----
    fig2, ax2 = plt.subplots(figsize=(max(9, 0.9 * len(labels) + 3), 5.2))
    ax2.errorbar(x - 0.06, md, yerr=md_e, fmt="o", color="black",
                 label=r"Data  $\langle p\rangle$", capsize=3, ms=6)
    ax2.errorbar(x + 0.06, mm, yerr=mm_e, fmt="s", color="#3498db",
                 label=r"MC  $\langle p\rangle$", capsize=3, ms=6, mfc="none")
    ax2.axhline(BEAM, color="grey", ls="--", lw=1,
                label=f"Beam energy {BEAM:g} GeV")
    ax2.set_ylabel(r"Fitted mean momentum $\langle p\rangle$  [GeV]")
    lo = min(min(md), min(mm), BEAM) - 0.05
    hi = max(max(md), max(mm), BEAM) + 0.05
    ax2.set_ylim(lo, hi)
    add_hps_label(ax2)
    _xaxis(ax2)
    ax2.legend(fontsize=9, loc="upper left", bbox_to_anchor=(0.02, 0.88))
    fig2.tight_layout()
    out2 = f"{OUT_DIR}/mean_vs_hitpattern_top{TOPN}.pdf"
    fig2.savefig(out2); fig2.savefig(out2.replace(".pdf", ".png"), dpi=140)
    print("Saved:", out2)

    # ---- JSON: per-category data momentum-scale correction to the beam energy ----
    # For FEE electrons the true momentum is the beam energy, so the multiplicative
    # correction that maps a data track's reconstructed p onto the beam scale is
    #   scale = E_beam / <p>_data(category)   ->   p_corrected = p * scale
    # The lookup is keyed by hit_pattern; anything not listed uses "default_scale"
    # (the catch-all "other" category).
    import json
    categories, pattern_to_scale = [], {}
    default_scale, default_scale_err = None, None
    for rank, (lab, pat) in enumerate(zip(labels, pats), start=1):
        i = rank - 1
        scale = BEAM / md[i]
        scale_err = scale * (md_e[i] / md[i])
        entry = {
            "rank": rank,
            "label": lab,
            "hit_pattern": (int(pat) if pat is not None else None),
            "is_default": pat is None,
            "n_data": int(nd[i]),
            "mu_data": md[i], "mu_data_err": md_e[i],
            "mu_mc": mm[i], "mu_mc_err": mm_e[i],
            "sigma_over_mu_data": sd[i], "sigma_over_mu_mc": sm[i],
            "rel_smearing": smear[i],
            "scale_to_beam": scale, "scale_to_beam_err": scale_err,
        }
        categories.append(entry)
        if pat is None:
            default_scale, default_scale_err = scale, scale_err
        else:
            pattern_to_scale[str(int(pat))] = scale

    payload = {
        "description": ("Per-hit_pattern data momentum-scale correction to the "
                        "beam energy. Apply p_corr = p * scale, keyed by "
                        "hit_pattern; fall back to default_scale for patterns "
                        "not listed (the 'other' category)."),
        "beam_energy_gev": BEAM,
        "data_dir": DATA_DIR,
        "mc_dir": MC_DIR,
        "fit": {"p_min": PMIN, "p_max": PMAX, "nbins": NBINS,
                "fit_range": list(FIT_RANGE), "sigma_range": SIGMA_RANGE,
                "estimator": "iterative Gaussian peak (mu) over fit_range"},
        "hit_pattern_encoding": ("14-bit mask; bit b -> layer b//2+1, sensor A "
                                 "(b even)/B (b odd); full=16383"),
        "pattern_to_scale": pattern_to_scale,
        "default_scale": default_scale,
        "default_scale_err": default_scale_err,
        "categories": categories,
    }
    jout = f"{OUT_DIR}/hitpattern_scale_corrections.json"
    with open(jout, "w") as fh:
        json.dump(payload, fh, indent=2)
    print("Saved:", jout)


if __name__ == "__main__":
    main()
