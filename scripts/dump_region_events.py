#!/usr/bin/env python
"""Selection-first, full-info event dumper.

Chasing the bumps in the ABCD data counts: any bin that fluctuates high shows
up as a spike in the raw signal-region mass histograms. To inspect the *nature*
of those events without repeatedly loading the full 10% dataset, this tool does
a two-pass dump:

  Pass A (cheap, ~one normal load, but file-by-file so RAM stays tiny):
      read ONLY the selection branches, apply each region's cut, and record
      which files contain passing events and their local entry indices.

  Pass B (tiny):
      reopen ONLY the hit-files and read EVERY interpretable branch for ONLY
      the passing entries.

The passing events (a few hundred at most) are written to small artifacts you
can inspect endlessly with no reload:
  <out>/<tag>_events.pkl      pandas DataFrame of all scalar branches
  <out>/<tag>_events.csv      same, human-readable
  <out>/<tag>_full.parquet    awkward record with ALL branches (incl. per-track
                              / per-hit jagged arrays), for deep inspection
  <out>/<tag>_summary.txt     printed table sorted by mass

Reuses hpsplot's Sample._read_batch so aliases / TVector3 components / split
branch paths resolve exactly as in a normal config run.

Usage:
  python scripts/dump_region_events.py \
      examples/config_abcd_simp_v15_majd_10pc_5mev.yaml \
      --regions L1L1_A_bin1,L1L1_A_bin2,L1L2_A_bin1,L1L2_A_bin2,L2L2_A_bin1,L2L2_A_bin2 \
      --out debug/majd_5mev_sr_events
  # quick validation on the 1% set:
  #   ... --dir-override /sdf/data/hps/physics2021/preselection/v11/data_1pc/
  #   ... --max-files 50
"""
import argparse
import logging
from pathlib import Path

import awkward as ak
import numpy as np
import pandas as pd
import uproot

from hpsplot.config import load_config
from hpsplot.sample import Sample, _resolve_files
from hpsplot.region import Region
from hpsplot.utils import extract_branch_names, safe_evaluate

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("dump_region_events")


def _classify_aliases(aliased, aliases):
    """Split alias names into (tvec, split, expr) dicts exactly as Sample.load."""
    tvec, split, expr = {}, {}, {}
    for a in aliased:
        full = aliases[a]
        if full.endswith((".fX", ".fY", ".fZ")):
            tvec[a] = (full.rsplit(".", 1)[0], full.rsplit(".", 1)[1])
        elif "/" in full:
            split[a] = full
        else:
            expr[a] = full
    return tvec, split, expr


def _read_selection(sample, file_pattern, sel_branches, aliases):
    """Read only the selection branches for one file, aliases resolved."""
    branches = sorted(set(sel_branches))
    aliased = [b for b in branches if b in aliases]
    direct = [b for b in branches if b not in aliases]
    tvec, split, expr = _classify_aliases(aliased, aliases)
    expr_branches = list(expr.keys()) + direct
    tvec_parents = {bp for bp, _ in tvec.values()}
    return sample._read_batch(
        file_pattern, branches, expr_branches, expr, tvec, tvec_parents, split,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--regions", required=True,
                    help="Comma-separated region names to dump (union scanned in one pass).")
    ap.add_argument("--sample", default=None,
                    help="Sample name to read (default: first data sample).")
    ap.add_argument("--out", required=True, help="Output directory / tag prefix.")
    ap.add_argument("--dir-override", default=None,
                    help="Override the sample directory (e.g. point at data_1pc to validate).")
    ap.add_argument("--max-files", type=int, default=None,
                    help="Only scan the first N files (quick test).")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tree = cfg.tree

    # pick sample
    if args.sample:
        scfg = next(s for s in cfg.samples if s.name == args.sample)
    else:
        scfg = next(s for s in cfg.samples if s.sample_type == "data")
    if args.dir_override:
        scfg.directory = args.dir_override
        scfg.directories = [args.dir_override]
    sample = Sample(scfg)
    aliases = {**cfg.aliases, **scfg.aliases}

    # regions
    region_names = [r.strip() for r in args.regions.split(",") if r.strip()]
    region_map = {r.name: r for r in cfg.regions}
    regions = []
    for rn in region_names:
        if rn not in region_map:
            raise SystemExit(f"Region '{rn}' not in config")
        regions.append(Region(region_map[rn]))

    # union of selection branches
    sel_branches = set()
    for r in regions:
        sel_branches |= extract_branch_names(r.selection)
    logger.info("Selection branches: %s", sorted(sel_branches))

    # resolve file list (respecting run filters)
    files = _resolve_files(scfg.directories[0] if scfg.directories else scfg.directory,
                           run_min=scfg.run_min, run_max=scfg.run_max,
                           exclude_runs=scfg.exclude_runs)
    if args.max_files:
        files = files[:args.max_files]
    logger.info("Scanning %d files for regions %s", len(files), region_names)

    # ---- Pass A: find passing (file, entry, region-flags) -------------------
    hits = []  # list of dict: file, entry, per-region flags, + selection values
    n_pass_total = 0
    for fi, f in enumerate(files):
        part = _read_selection(sample, f"{f}:{tree}", sel_branches, aliases)
        n = len(next(iter(part.values()))) if part else 0
        if n == 0:
            continue
        # per-region masks
        masks = {r.name: safe_evaluate(r.selection, part) for r in regions}
        any_mask = np.zeros(n, dtype=bool)
        for m in masks.values():
            any_mask |= m
        idx = np.where(any_mask)[0]
        if len(idx) == 0:
            continue
        n_pass_total += len(idx)
        for e in idx:
            rec = {"source_file": f, "entry": int(e)}
            for r in regions:
                rec[f"in_{r.name}"] = bool(masks[r.name][e])
            for b in sel_branches:
                rec[b] = float(part[b][e])
            hits.append(rec)
        if (fi + 1) % 100 == 0:
            logger.info("  ...scanned %d/%d files, %d passing so far",
                        fi + 1, len(files), n_pass_total)

    logger.info("Pass A done: %d passing events across %d files",
                n_pass_total, len({h['source_file'] for h in hits}))
    if not hits:
        logger.warning("No passing events; nothing to dump.")
        return

    # ---- Pass B: read ALL branches for the passing entries -------------------
    by_file = {}
    for h in hits:
        by_file.setdefault(h["source_file"], []).append(h["entry"])

    full_records = []   # list of ak.Record (one per event) with all branches
    for f, entries in by_file.items():
        entries = sorted(entries)
        lo, hi = entries[0], entries[-1] + 1
        t = uproot.open(f)[tree]
        good = {}
        for k in t.keys():
            try:
                arr = t[k].array(entry_start=lo, entry_stop=hi, library="ak")
            except Exception:
                continue
            good[k] = arr
        local = [e - lo for e in entries]
        for li in local:
            rec = {k: v[li] for k, v in good.items()}
            full_records.append(rec)

    # ---- write outputs -------------------------------------------------------
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    tag = outdir.name

    # scalar DataFrame from Pass A records (fast, always works)
    df = pd.DataFrame(hits)
    # sort by mass if available
    mass_col = next((c for c in df.columns if "mass" in c.lower()), None)
    if mass_col:
        df = df.sort_values(mass_col).reset_index(drop=True)
    df.to_pickle(outdir / f"{tag}_events.pkl")
    df.to_csv(outdir / f"{tag}_events.csv", index=False)

    # full awkward record (all branches, incl. jagged). Prefer parquet; fall
    # back to a pickled awkward array when pyarrow is unavailable (no extra deps).
    n_branches = -1
    full_path = None
    try:
        full_arr = ak.Array(full_records)
        n_branches = len(ak.fields(full_arr))
        try:
            full_path = outdir / f"{tag}_full.parquet"
            ak.to_parquet(full_arr, full_path)
        except Exception as exc:
            logger.info("parquet unavailable (%s); falling back to pickle.",
                        str(exc).split(":")[0])
            import pickle
            full_path = outdir / f"{tag}_full.pkl"
            with open(full_path, "wb") as fh:
                pickle.dump(full_arr, fh)
    except Exception as exc:
        logger.warning("Could not build/write full-info array: %s", exc)

    # summary table
    show_cols = [c for c in df.columns if c not in ("source_file",)]
    with open(outdir / f"{tag}_summary.txt", "w") as fh:
        fh.write(f"Regions: {region_names}\n")
        fh.write(f"Passing events: {len(df)}   hit-files: {len(by_file)}   "
                 f"branches captured: {n_branches}\n\n")
        fh.write(df[show_cols].to_string())
        fh.write("\n")
    logger.info("Wrote:\n  %s\n  %s\n  %s\n  %s",
                outdir / f"{tag}_events.pkl", outdir / f"{tag}_events.csv",
                full_path, outdir / f"{tag}_summary.txt")
    logger.info("Passing events: %d  | full-info branches captured: %d",
                len(df), n_branches)
    # quick per-region counts
    for r in regions:
        logger.info("  %s: %d events", r.name, int(df[f"in_{r.name}"].sum()))


if __name__ == "__main__":
    main()
