"""Pretty-print event dump JSON files as side-by-side tables.

Reads one or more JSON files produced by hpsplot.analysis.event_dump and
prints each group (file × region × sample) as a formatted table with one
column per event.

Usage
-----
    python scripts/compare_events.py events.json [events2.json ...] [OPTIONS]

Options
-------
    --fields FIELD [FIELD ...]   Only show these fields (default: all)
    --exclude FIELD [FIELD ...]  Fields to suppress (e.g. noisy raw branches)
    --max N                      Show at most N events per group (default: all)
    --sort FIELD                 Sort events within each group by this field
    --width W                    Column width for values (default: 14)
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _fmt_val(val, width):
    if val is None:
        return " " * width
    if isinstance(val, float):
        s = f"{val:.6g}"
    else:
        s = str(val)
    return s[:width].rjust(width)


def _print_table(group_label, records, fields, col_width, max_events):
    """Print a formatted table with one column per event."""
    if not records:
        print(f"\n[{group_label}] — no events\n")
        return

    if max_events is not None:
        records = records[:max_events]

    n = len(records)
    label_width = max(len(f) for f in fields)
    total_width = label_width + 2 + n * (col_width + 1)

    print()
    print(f"=== {group_label}  ({n} event{'s' if n != 1 else ''}) " + "=" * max(0, total_width - len(group_label) - 20))

    # Header row: event indices
    header = " " * (label_width + 2) + "".join(
        f"{'#' + str(i):>{col_width}} " for i in range(n)
    )
    print(header)
    print("-" * len(header))

    for field in fields:
        row = f"{field:<{label_width}}  "
        for rec in records:
            row += _fmt_val(rec.get(field), col_width) + " "
        print(row)

    print()


# ---------------------------------------------------------------------------
# Field selection helpers
# ---------------------------------------------------------------------------

def _meta_fields():
    return {"_region", "_sample", "_file"}


def _collect_fields(all_records, include=None, exclude=None):
    """Return the ordered list of fields to display."""
    exclude = set(exclude or []) | _meta_fields()

    if include:
        # Preserve user order, skip any not present
        seen = set(f for r in all_records for f in r)
        return [f for f in include if f in seen]

    # Auto-discover: union of all keys, sorted, metadata last
    seen = {}
    for rec in all_records:
        for k in rec:
            if k not in seen:
                seen[k] = True

    return [k for k in seen if k not in exclude]


# ---------------------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------------------

def _group_records(all_records, source_file):
    """Group records by (file, sample, region)."""
    groups = defaultdict(list)
    for rec in all_records:
        key = (source_file, rec.get("_sample", ""), rec.get("_region", ""))
        groups[key].append(rec)
    return groups


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Pretty-print event dump JSON files as per-event tables."
    )
    parser.add_argument("files", nargs="+", help="JSON files from event_dump")
    parser.add_argument("--fields", nargs="+", metavar="FIELD",
                        help="Only show these fields")
    parser.add_argument("--exclude", nargs="+", metavar="FIELD",
                        help="Fields to suppress")
    parser.add_argument("--max", type=int, default=None, dest="max_events",
                        help="Max events per group")
    parser.add_argument("--sort", metavar="FIELD",
                        help="Sort events within group by this field")
    parser.add_argument("--width", type=int, default=14,
                        help="Column width for values")
    args = parser.parse_args()

    for fpath in args.files:
        p = Path(fpath)
        if not p.exists():
            print(f"ERROR: file not found: {fpath}", file=sys.stderr)
            continue

        with open(p) as fh:
            all_records = json.load(fh)

        if not all_records:
            print(f"[{p.name}] — empty file")
            continue

        # Tag each record with its source file
        for rec in all_records:
            rec["_file"] = p.name

        fields = _collect_fields(all_records, include=args.fields, exclude=args.exclude)

        groups = _group_records(all_records, p.name)

        for (src_file, sample, region), records in sorted(groups.items()):
            if args.sort and args.sort in (records[0] if records else {}):
                records = sorted(records, key=lambda r: r.get(args.sort, 0))

            label = f"{src_file}  sample={sample}  region={region}"
            _print_table(label, records, fields, args.width, args.max_events)


if __name__ == "__main__":
    main()
