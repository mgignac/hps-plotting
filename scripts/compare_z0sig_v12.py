"""Compare data vs A' signal events passing the z0-product-significance region.

Loads v12 preselection ntuples directly (full kinematics: momentum components,
opening angle, recoil theta), applies the same four regions as
examples/config_event_dump.yaml, and prints a per-group statistical comparison
focused on displaced-A' topology discriminators.

    python scripts/compare_z0sig_v12.py
"""
import math
import numpy as np

from hpsplot.config import SampleConfig, RegionConfig
from hpsplot.region import Region
from hpsplot.sample import Sample
from hpsplot.utils import safe_evaluate

V12 = "/sdf/data/hps/physics2021/preselection/v12"
TREE = "preselection"

ALIASES = {
    "vertex_mass":   "vertex./vertex.invM_",
    "vertex_z":      "vertex./vertex.pos_.fZ",
    "ele_y0":        "ele./ele.track_/ele.track_.z0_",
    "pos_y0":        "pos./pos.track_/pos.track_.z0_",
    "ele_d0":        "ele./ele.track_/ele.track_.d0_",
    "pos_d0":        "pos./pos.track_/pos.track_.d0_",
    "ele_py":        "ele./ele.py_",
    "pos_py":        "pos./pos.py_",
    "ele_px":        "ele./ele.px_",
    "pos_px":        "pos./pos.px_",
    "ele_pz":        "ele./ele.pz_",
    "pos_pz":        "pos./pos.pz_",
}

# Direct scalar branches we need (selection + extra kinematics)
DIRECT = [
    "isL1L1", "psum", "vtx_proj_sig", "min_y0", "min_y0_vtx", "ele_y0err",
    "pos_y0err", "vtx_y_at_zero", "delta_y0_vtx_proj", "epem_opening_angle",
    "recoil_theta", "weight",
]

SAMPLES = [
    ("data",   f"{V12}/data_1pc/",                  "data"),
    ("ap_60",  f"{V12}/ap_signal_smeared/ap60MeV",  "signal"),
    ("ap_120", f"{V12}/ap_signal_smeared/ap120MeV", "signal"),
]

Z0SIG = ("ele_y0 * pos_y0 / "
         "sqrt((pos_y0 * ele_y0err)**2 + (ele_y0 * pos_y0err)**2)")

REGIONS = [
    ("window_60mev",
     f"isL1L1 & (psum > 3.0) & (vtx_proj_sig < 2.8) & (min_y0 > 0.20) & "
     "(vertex_mass > 0.055) & (vertex_mass < 0.065)"),
    ("window_120mev",
     f"isL1L1 & (psum > 3.0) & (vtx_proj_sig < 2.8) & (min_y0 > 0.20) & "
     "(vertex_mass > 0.115) & (vertex_mass < 0.125)"),
    ("window_60mev_z0sig",
     f"isL1L1 & (psum > 3.0) & (vtx_proj_sig < 2.8) & (({Z0SIG}) < -5.0) & "
     "(vertex_z > 5.0) & (vertex_mass > 0.055) & (vertex_mass < 0.065)"),
    ("window_120mev_z0sig",
     f"isL1L1 & (psum > 3.0) & (vtx_proj_sig < 2.8) & (({Z0SIG}) < -5.0) & "
     "(vertex_z > 5.0) & (vertex_mass > 0.115) & (vertex_mass < 0.125)"),
]


def derive(d):
    """Add derived kinematic quantities used in the comparison."""
    p_e = np.sqrt(d["ele_px"]**2 + d["ele_py"]**2 + d["ele_pz"]**2)
    p_p = np.sqrt(d["pos_px"]**2 + d["pos_py"]**2 + d["pos_pz"]**2)
    d["z0sig"]      = safe_evaluate(Z0SIG, d)
    d["mom_asym"]   = (p_e - p_p) / (p_e + p_p)           # energy sharing
    d["py_sum"]     = d["ele_py"] + d["pos_py"]           # transverse balance (~0 ideal)
    d["py_asym"]    = (d["ele_py"] + d["pos_py"]) / (np.abs(d["ele_py"]) + np.abs(d["pos_py"]))
    d["pt_ele"]     = np.sqrt(d["ele_px"]**2 + d["ele_py"]**2)
    d["pt_pos"]     = np.sqrt(d["pos_px"]**2 + d["pos_py"]**2)
    d["d0_product"] = d["ele_d0"] * d["pos_d0"]          # sign structure in bend plane
    d["d0_sum"]     = d["ele_d0"] + d["pos_d0"]
    return d


def stats(v, w=None):
    v = np.asarray(v, dtype=float)
    if v.size == 0:
        return "(empty)"
    if w is None:
        w = np.ones_like(v)
    order = np.argsort(v)
    vs, ws = v[order], w[order]
    cw = np.cumsum(ws)
    med = vs[np.searchsorted(cw, 0.5 * cw[-1])]
    mean = np.sum(vs * ws) / np.sum(ws)
    return f"med={med:+.3g}  mean={mean:+.3g}  min={vs[0]:+.3g}  max={vs[-1]:+.3g}"


VARS = ["z0sig", "vertex_z", "ele_d0", "pos_d0", "d0_product", "d0_sum",
        "ele_y0", "pos_y0", "epem_opening_angle", "recoil_theta", "mom_asym",
        "py_sum", "py_asym", "vtx_y_at_zero", "min_y0", "min_y0_vtx",
        "vtx_proj_sig", "pt_ele", "pt_pos", "vertex_mass"]


def main():
    results = {}  # (sample, region) -> dict of arrays
    for name, directory, stype in SAMPLES:
        sc = SampleConfig(name=name, directory=directory, sample_type=stype, tree=TREE)
        needed = list(set(DIRECT) | set(ALIASES.keys()))
        print(f"Loading {name} ...", flush=True)
        d = Sample(sc).load(needed, aliases=ALIASES)
        d = {k: np.asarray(v, dtype=float) for k, v in d.items()}
        d = derive(d)
        for rname, sel in REGIONS:
            mask = Region(RegionConfig(name=rname, selection=sel, label=rname)).apply(d)
            n = int(np.sum(mask))
            sub = {k: d[k][mask] for k in VARS}
            sub["weight"] = d["weight"][mask]
            results[(name, rname)] = (n, sub)
            print(f"  {name:6s} / {rname:20s}: {n} pass", flush=True)

    print("\n" + "=" * 78)
    print("COMPARISON  (signal columns weighted by lifetime weight)")
    print("=" * 78)
    cols = [("ap_120", "window_120mev_z0sig"),
            ("data",   "window_120mev_z0sig"),
            ("data",   "window_60mev_z0sig")]
    for key in cols:
        n, sub = results[key]
        w = sub["weight"] if key[0] != "data" else None
        print(f"\n--- {key[0]} / {key[1]}  (N={n}) ---")
        for v in VARS:
            print(f"   {v:22s} {stats(sub[v], w)}")

    print("\n" + "=" * 78)
    print("vertex_z detail")
    print("=" * 78)
    for key in cols:
        n, sub = results[key]
        vz = np.sort(np.asarray(sub["vertex_z"]))
        if key[0] == "data":
            print(f"\n{key[0]} / {key[1]} (N={n}) sorted vertex_z [mm]:")
            print("  " + "  ".join(f"{x:.2f}" for x in vz))
        else:
            w = np.asarray(sub["weight"])[np.argsort(np.asarray(sub["vertex_z"]))]
            cw = np.cumsum(w) / np.sum(w)
            qs = {p: vz[np.searchsorted(cw, p)] for p in (0.1, 0.25, 0.5, 0.75, 0.9)}
            frac_disp = np.sum(w[vz > 5.0]) / np.sum(w)
            print(f"\n{key[0]} / {key[1]} (N={n}, weighted) vertex_z quantiles [mm]: "
                  + "  ".join(f"p{int(p*100)}={q:.2f}" for p, q in qs.items()))
            print(f"   weighted fraction with vertex_z > 5 mm: {frac_disp:.2f}")
    for key in cols:
        if key[0] != "data":
            continue
        n, sub = results[key]
        vz = np.asarray(sub["vertex_z"])
        print(f"   {key[1]}: fraction vertex_z>5mm = {np.mean(vz>5.0):.2f}, "
              f">10mm = {np.mean(vz>10.0):.2f}, <0mm = {np.mean(vz<0.0):.2f}")


if __name__ == "__main__":
    main()
