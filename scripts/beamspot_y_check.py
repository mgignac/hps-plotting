"""Data-driven check of whether vtx_y_at_zero for the passing events is just the
beamspot offset.

Measures the beamspot y (central value of vtx_y_at_zero) and its event-to-event
spread from a generic, high-stats prompt L1L1 data sample, then compares the
z0sig-passing events to that reference. Uses a subset of data files for speed.

    python scripts/beamspot_y_check.py
"""
import glob
import numpy as np
import uproot

DATA = "/sdf/data/hps/physics2021/preselection/v12/data_1pc"
TREE = "preselection"
NFILES = 25  # subset for speed; ~6-7M events

B = {
    "isL1L1": "isL1L1", "psum": "psum", "vtx_proj_sig": "vtx_proj_sig",
    "min_y0": "min_y0", "ele_y0err": "ele_y0err", "pos_y0err": "pos_y0err",
    "vtx_y_at_zero": "vtx_y_at_zero",
    "vertex_mass": "vertex./vertex.invM_",
    "vertex_z": "vertex./vertex.pos_.fZ",
    "ele_y0": "ele./ele.track_/ele.track_.z0_",
    "pos_y0": "pos./pos.track_/pos.track_.z0_",
    "vtx_y": "vertex./vertex.pos_.fY",
}


def desc(tag, y):
    y = np.asarray(y, dtype=float)
    if y.size == 0:
        print(f"  {tag:42s} N=0")
        return
    q = np.percentile(y, [16, 50, 84])
    print(f"  {tag:42s} N={y.size:>8d}  median={q[1]:+.4f}  "
          f"mean={y.mean():+.4f}  RMS={y.std():.4f}  "
          f"[16,84]%=[{q[0]:+.3f},{q[2]:+.3f}]")


def main():
    files = sorted(glob.glob(f"{DATA}/*.root"))[:NFILES]
    cols = {k: [] for k in B}
    for f in files:
        with uproot.open(f"{f}:{TREE}") as t:
            a = t.arrays(list(B.values()), library="np")
        for k, v in B.items():
            cols[k].append(np.asarray(a[v], dtype=float))
    d = {k: np.concatenate(v) for k, v in cols.items()}

    isL1L1 = d["isL1L1"].astype(bool)
    z0sig = (d["ele_y0"] * d["pos_y0"] /
             np.sqrt((d["pos_y0"] * d["ele_y0err"])**2 +
                     (d["ele_y0"] * d["pos_y0err"])**2))

    base = isL1L1 & (d["psum"] > 3.0)
    prompt = base & (d["vertex_z"] < 5.0) & (d["vertex_z"] > -5.0)
    m120 = (d["vertex_mass"] > 0.115) & (d["vertex_mass"] < 0.125)
    sel = base & (d["vtx_proj_sig"] < 2.8) & (z0sig < -5.0) & (d["vertex_z"] > 5.0) & m120

    print(f"Beamspot-y reference from {len(files)} files "
          f"({d['isL1L1'].size} preselection events)\n")
    print("vtx_y_at_zero (pair trajectory extrapolated to z=0):")
    desc("ALL isL1L1, psum>3", d["vtx_y_at_zero"][base])
    desc("prompt isL1L1 (|vtx_z|<5)", d["vtx_y_at_zero"][prompt])
    desc("prompt isL1L1, 120 MeV window", d["vtx_y_at_zero"][prompt & m120])
    desc(">>> z0sig<-5 & vtx_z>5 & 120win (signal-ish)", d["vtx_y_at_zero"][sel])
    print("\nraw vertex y position (vtx_y) [mm]:")
    desc("prompt isL1L1 (|vtx_z|<5)", d["vtx_y"][prompt])
    desc(">>> z0sig<-5 & vtx_z>5 & 120win", d["vtx_y"][sel])


if __name__ == "__main__":
    main()
