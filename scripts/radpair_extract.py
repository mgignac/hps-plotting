"""Per-event truth (status-3 pre-FSR, status-1 post-FSR leptons, FSR photons) and loose reco V0 from a recon ntuple."""
import ROOT, sys, numpy as np
ROOT.gSystem.Load("libevent.so")
fin, fout = sys.argv[1], sys.argv[2]
f = ROOT.TFile.Open(fin); t = f.Get("HPS_Event")
mc = ROOT.std.vector("MCParticle*")(); t.SetBranchAddress("MCParticle", mc)
vt = ROOT.std.vector("Vertex*")(); t.SetBranchAddress("UnconstrainedV0Vertices_KF", vt)
pt = ROOT.std.vector("Particle*")(); t.SetBranchAddress("ParticlesOnUVertices_KF", pt)
rows = []
for i in range(t.GetEntries()):
    t.GetEntry(i)
    s3, s1p, s1m, g = [], [], [], 0.0
    par = None
    for p in mc:
        mp = p.getMomPDG()
        if mp not in (622, 623): continue
        par = mp
        pdg, gs, E = p.getPDG(), p.getGenStatus(), p.getEnergy()
        if gs == 3 and abs(pdg) in (11, 22): s3.append((pdg, round(E, 6)))
        if gs == 1:
            if pdg == -11: s1p.append(E)
            elif pdg == 11: s1m.append(E)
            elif pdg == 22: g += E
    key = hash(tuple(sorted(s3)))
    # pre-FSR totals for this event
    E3p = sum(E for pdg, E in s3 if pdg == -11)
    E3m = sum(E for pdg, E in s3 if pdg == 11)
    # reco: loose V0 (e+ p>0.4, 0.2<e- p<2.9, psum<4); keep the highest-psum one
    best = (np.nan, np.nan, np.nan)
    for v in vt:
        ps = v.getParticles()
        if ps.GetEntries() != 2: continue
        mom = {}
        for j in range(2):
            q = ps.At(j)
            m = q.getMomentum(); mom[q.getCharge()] = np.array([m[0], m[1], m[2]])
        if 1 not in mom or -1 not in mom: continue
        pe, pp = np.linalg.norm(mom[-1]), np.linalg.norm(mom[1])
        s = np.linalg.norm(mom[-1] + mom[1])
        if pp > 0.4 and 0.2 < pe < 2.9 and s < 4.0 and (np.isnan(best[0]) or s > best[0]):
            best = (s, pe, pp)
    lo = min([E for pdg, E in s3 if pdg == 11], default=0.0)
    rows.append((key, E3p, E3m, lo, sum(s1p), sum(s1m), g, len(s1p) + len(s1m)) + best)
a = np.array(rows, dtype=[("key", "i8"), ("E3p", "f8"), ("E3m", "f8"), ("E3mlo", "f8"), ("E1p", "f8"), ("E1m", "f8"), ("Egam", "f8"), ("nlep", "i4"),
                          ("psum", "f8"), ("ele_p", "f8"), ("pos_p", "f8")])
np.save(fout, a)
print(fin, len(a), "with V0:", np.isfinite(a["psum"]).sum())
