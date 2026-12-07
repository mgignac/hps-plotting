"""Dump per-event properties for events passing tight selections.

Discovers all scalar branches from the first ROOT file, applies region
selections, and writes one JSON record per passing event.

Usage
-----
    python -m hpsplot.analysis.event_dump <config.yaml> [-v] [-n MAX_EVENTS]
"""

import argparse
import json
import logging
from pathlib import Path

import uproot
import numpy as np
import yaml

from ..config import SampleConfig, RegionConfig
from ..region import Region
from ..sample import Sample
from ..utils import extract_branch_names, safe_evaluate

logger = logging.getLogger("hpsplot.analysis.event_dump")


# ---------------------------------------------------------------------------
# Branch discovery
# ---------------------------------------------------------------------------

def _is_scalar_branch(branch):
    """Return True if the uproot branch appears to hold one scalar per event."""
    try:
        interp = branch.interpretation
    except Exception:
        return False
    cls = type(interp).__name__
    # Accept only plain numeric arrays (AsArray, AsDtype, AsNumpy, AsDouble32, AsFloat16)
    # Reject jagged (AsJagged), objects (AsObjects), TString, etc.
    if cls in ("AsJagged", "AsObjects", "AsStridedObjects", "AsGrouped"):
        return False
    # Reject fixed-size arrays (shape has extra dimensions beyond the event axis)
    try:
        shape = interp.shape
        if shape and any(d > 1 for d in shape):
            return False
    except AttributeError:
        pass
    return True


def discover_scalar_branches(sample_config, tree_name, exclude=None):
    """Return list of scalar branch names from the first file of *sample_config*.

    Parameters
    ----------
    sample_config : SampleConfig
    tree_name : str
    exclude : set of str, optional
        Branch names to skip.

    Returns
    -------
    list of str
    """
    exclude = set(exclude or [])
    from ..sample import _resolve_files
    import glob as _glob

    d = sample_config.directories[0]
    if "*" in d:
        files = sorted(_glob.glob(d))
    else:
        p = Path(d)
        if p.suffix == ".root":
            files = [str(p)]
        else:
            files = sorted(str(f) for f in p.glob("*.root"))

    if not files:
        raise FileNotFoundError(f"No ROOT files found in '{d}'")

    probe = files[0]
    logger.info("Discovering branches from: %s", probe)

    with uproot.open(probe) as f:
        tree = f[tree_name]
        scalar_branches = [
            b.name for b in tree.branches
            if _is_scalar_branch(b) and b.name not in exclude
        ]

    logger.info("Found %d scalar branches", len(scalar_branches))
    return scalar_branches


# ---------------------------------------------------------------------------
# Core dump logic
# ---------------------------------------------------------------------------

def _to_python(val):
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        return float(val)
    if isinstance(val, np.bool_):
        return bool(val)
    return val


def _build_event_records(data, mask, branch_names, region_name, sample_name, weights=None):
    """Build a list of dicts, one per passing event."""
    records = []
    indices = np.where(mask)[0]
    for i in indices:
        rec = {"_region": region_name, "_sample": sample_name}
        if weights is not None:
            rec["_weight"] = float(weights[i])
        for b in branch_names:
            rec[b] = _to_python(data[b][i])
        records.append(rec)
    return records


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run(config_path, max_events=None):
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)

    tree_name    = cfg.get("tree", "preselection")
    output_path  = Path(cfg.get("output", "event_dump.json"))
    aliases      = cfg.get("aliases", {})
    exclude_br   = set(cfg.get("exclude_branches", []))
    max_events   = max_events or cfg.get("max_events", None)

    samples_list  = cfg.get("samples", [])
    regions_list  = cfg.get("regions", [])

    if not samples_list:
        raise ValueError("Config must have at least one sample.")
    if not regions_list:
        raise ValueError("Config must have at least one region.")

    region_objects = []
    for rinfo in regions_list:
        rc = RegionConfig(
            name=rinfo["name"],
            selection=rinfo.get("selection", ""),
            label=rinfo.get("label", rinfo["name"]),
        )
        region_objects.append(Region(rc))

    all_records = []

    for sample_info in samples_list:
        sc = SampleConfig(
            name=sample_info["name"],
            directory=sample_info["directory"],
            sample_type=sample_info.get("sample_type", "data"),
            tree=tree_name,
        )
        weight_expr   = sample_info.get("weight", None)
        sample_max    = sample_info.get("max_events", max_events)

        # Discover scalar branches from first file of this sample
        scalar_branches = discover_scalar_branches(sc, tree_name, exclude=exclude_br)

        # Collect all branch names needed: scalars + aliases + selection + weight branches
        needed = set(scalar_branches)
        for r in region_objects:
            needed |= extract_branch_names(r.selection)
        if weight_expr:
            needed |= extract_branch_names(weight_expr)
        # Only pass aliases that are actually referenced by this sample — avoids
        # trying to load signal-only branches (e.g. true_ap.vtx_z_) from data files.
        sample_aliases = {k: v for k, v in aliases.items() if k in needed}
        needed -= set(aliases.keys())

        sample = Sample(sc)
        data = sample.load(list(needed) + list(sample_aliases.keys()), aliases=sample_aliases)

        # Add alias values into data dict so they're available for weight eval
        for alias_name in aliases:
            if alias_name not in data:
                try:
                    data[alias_name] = np.asarray(
                        safe_evaluate(aliases[alias_name], data), dtype=float
                    )
                except Exception:
                    pass

        # Evaluate per-event weight if specified
        weights = None
        if weight_expr:
            weights = np.asarray(safe_evaluate(weight_expr, data), dtype=float)

        # All branch names to include in output (scalars + aliases that loaded)
        output_branches = [b for b in scalar_branches if b in data]
        output_branches += [a for a in aliases if a in data]

        for region in region_objects:
            mask = region.apply(data)
            n_pass = int(np.sum(mask))
            logger.info(
                "Sample '%s', region '%s': %d / %d events pass",
                sc.name, region.name, n_pass, len(mask),
            )

            records = _build_event_records(
                data, mask, output_branches, region.name, sc.name, weights=weights
            )

            if sample_max is not None:
                records = records[:sample_max]

            all_records.extend(records)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as fh:
        json.dump(all_records, fh, indent=2)

    logger.info("Wrote %d event records to %s", len(all_records), output_path)
    print(f"Wrote {len(all_records)} events → {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Dump per-event properties for events passing tight selections.")
    parser.add_argument("config", help="Path to event dump YAML config")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("-n", "--max-events", type=int, default=None,
                        help="Max events to dump per sample/region combination")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s  %(name)s  %(message)s",
    )

    run(args.config, max_events=args.max_events)


if __name__ == "__main__":
    main()
