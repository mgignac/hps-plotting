"""ROOT file reading via uproot."""

import json
import logging
import os
import re
from pathlib import Path

import awkward as ak
import numpy as np
import uproot

from .config import SampleConfig
from .utils import extract_branch_names

logger = logging.getLogger(__name__)

# Pattern to extract run number from data filenames like merged_hps_014187_job1.root
_RUN_RE = re.compile(r"_(\d{5,6})_")

# Files read per batch during load(). Reading in batches (rather than a single
# uproot.concatenate over the whole file list) bounds peak memory: each batch's
# awkward array is converted to numpy and freed before the next batch, so the
# high-water mark is roughly the final numpy dict plus one batch, instead of a
# full-dataset awkward array held alongside its numpy copy. Override with the
# HPSPLOT_LOAD_BATCH_FILES environment variable.
_DEFAULT_LOAD_BATCH_FILES = 40


def _load_batch_files():
    """Number of ROOT files to read per batch in ``Sample.load`` (env-overridable)."""
    try:
        v = int(os.environ.get("HPSPLOT_LOAD_BATCH_FILES", ""))
        if v > 0:
            return v
    except (ValueError, TypeError):
        pass
    return _DEFAULT_LOAD_BATCH_FILES


def parse_lumi_file(lumi_path):
    """Parse a run-by-run luminosity text file.

    Expected format (whitespace-delimited, header line, dashes separator):
        Run  Found  Expected  Fraction  Luminosity
        -------
        14185  42  827  5.08%  0.018638
        14187   0  N/A    N/A       N/A

    Returns
    -------
    dict
        Mapping of run number (int) to luminosity (float).
        Runs with N/A luminosity are omitted.
    """
    run_lumi = {}
    with open(lumi_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(("Run", "-", "Total", "Runs")):
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                run = int(parts[0])
            except ValueError:
                continue
            if parts[4] == "N/A":
                continue
            try:
                lumi = float(parts[4])
            except ValueError:
                continue
            run_lumi[run] = lumi
    return run_lumi


def _filter_readable(files, tree_name):
    """Return only files that contain *tree_name* as a top-level key.

    Silently skips files that are unreadable or have no keys (corrupt/empty).
    Opening a ROOT file to read its directory is fast even for large files.
    """
    import uproot as _uproot
    good = []
    for f in files:
        try:
            keys = _uproot.open(f).keys(cycle=False)
            if any(k == tree_name or k.startswith(tree_name + ";") for k in keys):
                good.append(f)
            else:
                logger.warning("Skipping '%s': tree '%s' not found (keys: %s)", f, tree_name, keys[:4])
        except Exception as exc:
            logger.warning("Skipping unreadable file '%s': %s", f, exc)
    return good


def _resolve_files(directory, run_min=None, run_max=None, exclude_runs=None, runs=None):
    """Return a list of .root file paths from *directory*, optionally filtered by run number.

    Handles directories, single .root files, and glob patterns (with ``*``).
    When *run_min* and/or *run_max* are given, only files whose run number
    (parsed from the filename via ``_RUN_RE``) falls within [run_min, run_max]
    are included.  Files with no parseable run number are always included.
    Runs listed in *exclude_runs* are always skipped; when *runs* is given,
    only those run numbers are kept.
    """
    import glob as globmod

    exclude = set(exclude_runs) if exclude_runs else set()
    include = set(runs) if runs else None

    if "*" in str(directory):
        candidates = sorted(globmod.glob(str(directory)))
    else:
        p = Path(directory)
        if p.suffix == ".root":
            candidates = [str(p)]
        else:
            candidates = sorted(str(f) for f in p.glob("*.root"))

    if run_min is None and run_max is None and not exclude and include is None:
        return candidates

    filtered = []
    for fpath in candidates:
        m = _RUN_RE.search(Path(fpath).name)
        if m:
            run = int(m.group(1))
            if run_min is not None and run < run_min:
                continue
            if run_max is not None and run > run_max:
                continue
            if run in exclude:
                continue
            if include is not None and run not in include:
                continue
        filtered.append(fpath)

    return filtered


def _extract_runs_from_path(data_dir):
    """Extract unique run numbers from ROOT filenames in a path.

    Handles directories, single .root files, and glob patterns (with ``*``).
    """
    import glob as globmod

    runs = set()
    data_dir = str(data_dir)

    if "*" in data_dir:
        # User-supplied glob pattern
        for fpath in globmod.glob(data_dir):
            m = _RUN_RE.search(Path(fpath).name)
            if m:
                runs.add(int(m.group(1)))
    else:
        p = Path(data_dir)
        if p.suffix == ".root":
            m = _RUN_RE.search(p.name)
            if m:
                runs.add(int(m.group(1)))
        else:
            for root_file in sorted(p.glob("*.root")):
                m = _RUN_RE.search(root_file.name)
                if m:
                    runs.add(int(m.group(1)))
    return runs


def enumerate_runs(directories, run_min=None, run_max=None, exclude_runs=None):
    """Group ROOT files by run number.

    Returns ``[(run_label, [filepaths]), ...]`` sorted by run number (numeric
    where possible).  Files sharing a run number (e.g. different segments) are
    collected into a single list so they can be processed together.  Files whose
    names contain no recognised run number are grouped under their filename stem.
    Respects *run_min* / *run_max* / *exclude_runs* (parsed from the filename via
    ``_RUN_RE``).
    """
    import glob as globmod

    exclude = set(exclude_runs) if exclude_runs else set()

    runs = {}   # run_label → [fpath, ...]
    for d in directories:
        d = str(d)
        if "*" in d:
            candidates = sorted(globmod.glob(d))
        else:
            p = Path(d)
            candidates = [str(p)] if p.suffix == ".root" else sorted(str(f) for f in p.glob("*.root"))
        for fpath in candidates:
            m = _RUN_RE.search(Path(fpath).name)
            if m:
                run = int(m.group(1))
                if run_min is not None and run < run_min:
                    continue
                if run_max is not None and run > run_max:
                    continue
                if run in exclude:
                    continue
                label = str(run)
            else:
                label = Path(fpath).stem
            runs.setdefault(label, []).append(fpath)

    def _sort_key(lbl):
        try:
            return (0, int(lbl))
        except ValueError:
            return (1, lbl)

    return sorted(runs.items(), key=lambda kv: _sort_key(kv[0]))


def compute_luminosity(directories, lumi_file, run_min=None, run_max=None, exclude_runs=None,
                       runs=None):
    """Compute total luminosity by matching data files to a run-lumi table.

    Scans ROOT files in *directories*, extracts run numbers from their
    filenames, then sums the corresponding luminosities from *lumi_file*.

    Parameters
    ----------
    directories : list of str
        Directories (or file paths / glob patterns) containing data ROOT files.
    lumi_file : str, Path, or list of these
        Run-by-run luminosity text file(s); with several files the per-run
        luminosities are summed (e.g. one file per merge batch).
    run_min : int, optional
        Only include runs >= run_min.
    run_max : int, optional
        Only include runs <= run_max.
    exclude_runs : list of int, optional
        Run numbers to exclude entirely.
    runs : list of int, optional
        If given, only these run numbers are included.

    Returns
    -------
    float
        Total integrated luminosity for the runs present in *directories*.
    """
    # A list of lumi files (e.g. one per merge batch) is summed run by run
    lumi_files = [lumi_file] if isinstance(lumi_file, (str, Path)) else list(lumi_file)
    run_lumi = {}
    for lf in map(Path, lumi_files):
        if not lf.exists():
            logger.warning("Lumi file not found: %s", lf)
            return 0.0
        for run, lumi in parse_lumi_file(lf).items():
            run_lumi[run] = run_lumi.get(run, 0.0) + lumi

    # Extract unique run numbers across all directories, respecting run filter
    runs_found = set()
    for d in directories:
        for fpath in _resolve_files(d, run_min=run_min, run_max=run_max,
                                    exclude_runs=exclude_runs, runs=runs):
            m = _RUN_RE.search(Path(fpath).name)
            if m:
                runs_found.add(int(m.group(1)))

    # Sum luminosities
    total_lumi = 0.0
    missing = []
    for run in sorted(runs_found):
        if run in run_lumi:
            total_lumi += run_lumi[run]
        else:
            missing.append(run)

    if missing:
        logger.warning(
            "Runs in data but not in lumi file (or N/A): %s",
            ", ".join(str(r) for r in missing),
        )

    logger.info(
        "Luminosity from %d runs: %.6f",
        len(runs_found) - len(missing), total_lumi,
    )
    return total_lumi


class Sample:
    """Wraps a SampleConfig and provides data loading from ROOT files."""

    def __init__(self, config: SampleConfig):
        self.config = config
        self.name = config.name
        self.sample_type = config.sample_type
        self.label = config.label
        self.color = config.color
        self.weight_expr = config.weight
        self.scale = config.scale
        self._data = None

    @property
    def weight_scan_exprs(self):
        """Return ``[(label, weight_expression), ...]`` for this sample.

        When ``weight_scan`` entries are defined in the config, they are
        returned directly.  Otherwise falls back to a single entry using the
        default ``weight`` field, so callers can always iterate without
        checking for the scan explicitly.
        """
        if self.config.weight_scan:
            return [(e.label, e.weight) for e in self.config.weight_scan]
        return [(self.name, self.weight_expr)]

    def load(self, branches, aliases=None):
        """Load specified branches from all ROOT files in the sample directory.

        When ``weight_scan`` is populated the branches needed by every scan
        weight expression are automatically added to the request, so the
        returned data dict is ready for all weight evaluations without a
        second load.

        Parameters
        ----------
        branches : set or list
            Branch names to read from the TTree (may include alias names).
        aliases : dict, optional
            Mapping of alias name to full ROOT branch path.

        Returns
        -------
        dict
            Mapping of branch name to numpy array.
        """
        from .utils import extract_branch_names as _ebn
        branches = set(branches)
        # Auto-include branches required by each scan weight expression
        for entry in self.config.weight_scan:
            branches |= _ebn(entry.weight)
        if self.config.eps2_scan is not None:
            es = self.config.eps2_scan
            branches |= _ebn(es.z_branch)
            branches |= _ebn(es.betagamma_branch)
            branches |= _ebn(es.base_weight)
            for stage in es.signal_stages:
                branches |= _ebn(stage.selection)

        tree = self.config.tree
        aliases = aliases or {}

        # Build list of uproot patterns from all directories
        run_min = self.config.run_min
        run_max = self.config.run_max
        exclude_runs = self.config.exclude_runs or []
        runs = self.config.runs or []
        needs_run_filter = (run_min is not None or run_max is not None
                            or bool(exclude_runs) or bool(runs))

        patterns = []
        for d in self.config.directories:
            p = Path(d)
            if needs_run_filter:
                # Expand to individual files so we can filter by run number
                files = _resolve_files(d, run_min=run_min, run_max=run_max,
                                       exclude_runs=exclude_runs, runs=runs)
                if not files:
                    logger.warning(
                        "No files found for sample '%s' in '%s' after run filtering "
                        "(run_min=%s, run_max=%s).",
                        self.name, d, run_min, run_max,
                    )
                patterns.extend(f"{f}:{tree}" for f in files)
            elif "*" in d:
                import glob as _globmod
                files = _filter_readable(sorted(_globmod.glob(str(d))), tree)
                patterns.extend(f"{f}:{tree}" for f in files)
            elif p.suffix == ".root":
                patterns.append(f"{p}:{tree}")
            else:
                files = _filter_readable(sorted(str(f) for f in p.glob("*.root")), tree)
                patterns.extend(f"{f}:{tree}" for f in files)

        if not patterns:
            raise ValueError(
                f"Sample '{self.name}': no ROOT files found after run filtering "
                f"(run_min={run_min}, run_max={run_max})."
            )

        if needs_run_filter:
            logger.info(
                "Run filter applied to '%s': run_min=%s, run_max=%s → %d file(s)",
                self.name, run_min, run_max, len(patterns),
            )

        pattern = patterns if len(patterns) > 1 else patterns[0]

        branches = sorted(set(branches))

        # Separate aliased branches from direct branches
        aliased = [b for b in branches if b in aliases]
        direct = [b for b in branches if b not in aliases]

        logger.info("Loading sample '%s' from %s",
                     self.name, patterns if len(patterns) > 1 else patterns[0])
        logger.debug("  branches: %s", branches)
        if aliased:
            logger.debug("  aliases: %s", {a: aliases[a] for a in aliased})

        # Resolve aliases into three categories based on path type:
        #   tvec_aliases:  .fX/.fY/.fZ suffix  → read parent via filter_name, extract component
        #   split_aliases: contains "/"         → read via filter_name (not valid Python syntax)
        #   expr_aliases:  everything else      → pass to uproot expressions+aliases
        tvec_aliases = {}    # alias_name -> (parent_path, component)
        split_aliases = {}   # alias_name -> full_branch_path
        expr_aliases = {}    # alias_name -> full_branch_path
        for a in aliased:
            full_path = aliases[a]
            if full_path.endswith((".fX", ".fY", ".fZ")):
                component = full_path.rsplit(".", 1)[1]  # "fX", "fY", or "fZ"
                branch_path = full_path.rsplit(".", 1)[0]  # path without .fX
                tvec_aliases[a] = (branch_path, component)
            elif "/" in full_path:
                # Paths like "vert./vert.invM_" or "track./track.phi0_" contain "/"
                # and are not valid Python expressions — read directly via filter_name
                split_aliases[a] = full_path
            else:
                expr_aliases[a] = full_path

        # Only expr aliases and direct branches go through the expression pipeline
        expr_branches = list(expr_aliases.keys()) + direct

        # TVector3 parent branches (paths with /) — read separately via filter_name
        tvec_parents = set()
        for branch_path, _ in tvec_aliases.values():
            tvec_parents.add(branch_path)

        # Read the file list in batches, converting each batch to numpy and
        # freeing its awkward arrays before the next batch. This bounds peak
        # memory to roughly the final numpy dict plus one batch, avoiding a
        # full-dataset awkward array (which uproot.concatenate over the whole
        # list would build) held alongside its numpy copy.
        pattern_list = pattern if isinstance(pattern, list) else [pattern]
        batch_size = _load_batch_files()
        batches = [pattern_list[i:i + batch_size]
                   for i in range(0, len(pattern_list), batch_size)]
        multi_batch = len(batches) > 1
        if multi_batch:
            logger.info("  Reading %d files in %d batches of up to %d",
                        len(pattern_list), len(batches), batch_size)

        chunks = {b: [] for b in branches}   # branch -> list of numpy arrays
        total = 0
        for bi, batch in enumerate(batches):
            batch_pattern = batch if len(batch) > 1 else batch[0]
            part = self._read_batch(
                batch_pattern, branches, expr_branches, expr_aliases,
                tvec_aliases, tvec_parents, split_aliases,
            )
            n = len(next(iter(part.values()))) if part else 0
            total += n
            for b in branches:
                chunks[b].append(part[b])
            if multi_batch:
                logger.debug("  batch %d/%d: %d file(s), %d events (running total %d)",
                             bi + 1, len(batches), len(batch), n, total)

        # Concatenate numpy chunks branch-by-branch, freeing each branch's chunk
        # list as we go so the transient overhead stays near one branch's worth.
        self._data = {}
        for b in branches:
            self._data[b] = (chunks[b][0] if len(chunks[b]) == 1
                             else np.concatenate(chunks[b]))
            chunks[b] = None

        if self._data:
            logger.info("  Loaded %d events", len(next(iter(self._data.values()))))
        return self._data

    def _read_batch(self, pattern, branches, expr_branches, expr_aliases,
                    tvec_aliases, tvec_parents, split_aliases):
        """Read one batch of files and return ``{branch: numpy array}``.

        Performs the three reads (scalar expressions, TVector3 parents,
        split-path branches) over *pattern* and converts the resulting awkward
        arrays to numpy. The awkward arrays are local to this call, so they are
        released once the batch's numpy dict is built.
        """
        try:
            # Main read: all scalar branches via expressions
            if expr_branches:
                arrays = uproot.concatenate(
                    pattern,
                    expressions=expr_branches,
                    aliases=expr_aliases if expr_aliases else None,
                    library="ak",
                )
            else:
                arrays = None

            # Separate read for TVector3 parent branches
            tvec_arrays = None
            if tvec_parents:
                tvec_parents_set = set(tvec_parents)
                tvec_arrays = uproot.concatenate(
                    pattern,
                    filter_name=lambda name: any(
                        name == p or name == p + "."
                        or name.startswith(p + ".") or name.startswith(p + "/")
                        for p in tvec_parents_set
                    ),
                    library="ak",
                )

            # Separate read for split-path branches (e.g. "vert./vert.invM_")
            split_arrays = None
            if split_aliases:
                split_paths = set(split_aliases.values())
                split_arrays = uproot.concatenate(
                    pattern,
                    filter_name=lambda name: name in split_paths,
                    library="ak",
                )
                logger.debug("Split-branch fields loaded: %s", split_arrays.fields)

        except Exception as e:
            logger.error("Failed to load sample '%s': %s", self.name, e)
            raise

        # Convert awkward arrays to numpy
        out = {}
        for b in branches:
            if b in tvec_aliases:
                branch_path, component = tvec_aliases[b]
                short_name = branch_path.rsplit("/", 1)[-1] if "/" in branch_path else branch_path
                fields = tvec_arrays.fields
                logger.debug("TVector3 extract: branch=%s component=%s top_fields=%s",
                             short_name, component, fields)
                if short_name in fields:
                    out[b] = ak.to_numpy(getattr(tvec_arrays[short_name], component))
                elif short_name + "." in fields:
                    out[b] = ak.to_numpy(getattr(tvec_arrays[short_name + "."], component))
                elif component in fields:
                    out[b] = ak.to_numpy(tvec_arrays[component])
                else:
                    candidates = [f for f in fields
                                  if f == f"{short_name}.{component}"
                                  or (f.endswith(f".{component}") and short_name in f)]
                    if candidates:
                        out[b] = ak.to_numpy(tvec_arrays[candidates[0]])
                    else:
                        raise KeyError(
                            f"Cannot find TVector3 component '{component}' for branch "
                            f"'{short_name}'. Available top-level fields: {fields}"
                        )
            elif b in split_aliases:
                branch_path = split_aliases[b]
                fields = split_arrays.fields
                if branch_path in fields:
                    out[b] = ak.to_numpy(split_arrays[branch_path])
                else:
                    # Try the leaf name after the last "/"
                    leaf = branch_path.rsplit("/", 1)[-1]
                    if leaf in fields:
                        out[b] = ak.to_numpy(split_arrays[leaf])
                    else:
                        raise KeyError(
                            f"Cannot find split branch '{branch_path}' (alias '{b}'). "
                            f"Available fields: {fields}"
                        )
            else:
                out[b] = ak.to_numpy(arrays[b])

        return out

    @property
    def data(self):
        if self._data is None:
            raise RuntimeError(f"Sample '{self.name}' has not been loaded yet.")
        return self._data

    def get_lumi_weight(self, luminosity):
        """Compute luminosity scale factor from summary.json.

        Reads summary.json from the sample directory and computes:
            cross_section * luminosity / n_events

        where n_events = total_input_files * n_events_per_file.

        Parameters
        ----------
        luminosity : float
            Integrated luminosity.

        Returns
        -------
        tuple (lumi_weight, cross_section, n_events)
            lumi_weight : float — scale factor to multiply per-event weights by.
            cross_section : float — from summary.json (0 on fallback).
            n_events : int — generated events (0 on fallback).
        """
        fallback = (1.0, 0.0, 0)

        # Look for summary.json in the first directory
        path = Path(self.config.directories[0])
        if "*" in str(path):
            # Glob pattern — use parent directory
            summary_path = path.parent / "summary.json"
        elif path.suffix == ".root":
            summary_path = path.parent / "summary.json"
        else:
            summary_path = path / "summary.json"

        if not summary_path.exists():
            logger.warning(
                "summary.json not found for sample '%s' at %s — skipping lumi scaling",
                self.name, summary_path,
            )
            return fallback

        with open(summary_path) as f:
            summary = json.load(f)

        # Support both flat and nested (under "summary" key) layouts
        if "summary" in summary and isinstance(summary["summary"], dict):
            summary = summary["summary"]

        cross_section = summary.get("cross_section")
        total_input_files = summary.get("total_input_files")
        n_events_per_file = summary.get("n_events_per_file")

        if cross_section is None or total_input_files is None or n_events_per_file is None:
            missing = [k for k in ("cross_section", "total_input_files", "n_events_per_file")
                       if summary.get(k) is None]
            logger.warning(
                "summary.json for sample '%s' missing keys: %s — skipping lumi scaling",
                self.name, ", ".join(missing),
            )
            return fallback

        n_events = total_input_files * n_events_per_file
        if n_events <= 0:
            logger.warning(
                "n_events = 0 for sample '%s' — skipping lumi scaling", self.name,
            )
            return fallback

        lumi_weight = cross_section * luminosity / n_events
        return lumi_weight, cross_section, n_events

    def get_needed_branches(self, histogram_configs, region_configs):
        """Determine all branches needed for this sample's histograms, regions, and weights.

        Parameters
        ----------
        histogram_configs : list of HistogramConfig
        region_configs : list of RegionConfig

        Returns
        -------
        set
            Branch names to read.
        """
        branches = set()

        for h in histogram_configs:
            branches |= extract_branch_names(h.variable)
            if h.y_variable:
                branches |= extract_branch_names(h.y_variable)
            if h.z_variable:
                branches |= extract_branch_names(h.z_variable)

        for r in region_configs:
            branches |= extract_branch_names(r.selection)

        branches |= extract_branch_names(self.weight_expr)

        if self.config.selection:
            branches |= extract_branch_names(self.config.selection)

        return branches
