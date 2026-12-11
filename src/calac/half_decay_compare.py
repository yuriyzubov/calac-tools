r"""Command ``calac-half-decay-compare``: half-decay times of several data sets.

Reads ``events.csv`` tables written by ``calac-half-decay``, keeps the events
with a height of at least ``--min-height-snr`` x noise and a half-decay time
inside ``--min-s`` .. ``--max-s``, and draws one step line per data set: the
share (%) of that data set's events in each bar, so data sets of different
sizes can be compared. Writes into a new output folder:

- ``half_decay_compare.png``: the figure;
- ``README.md``: what the folder holds and every parameter that made it.

Example::

    calac-half-decay-compare --events a/events.csv b/events.csv --labels A B \\
        --min-height-snr 10 --min-s 1 --max-s 8 --out compare/
"""

from __future__ import annotations

import argparse
import datetime
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from calac import plotting
from calac.half_decay import group_events
from calac.provenance import code_version, relative_path


def load_series(
    csv: str | Path, label: str, min_height_snr: float, min_s: float, max_s: float
) -> plotting.Series:
    """Half-decay times of one events table that pass the limits.

    Parameters
    ----------
    csv
        ``events.csv`` written by ``calac-half-decay``.
    label
        Name of the data set.
    min_height_snr
        Minimum event height, in units of noise.
    min_s, max_s
        Time window for the half-decay times, seconds.

    Returns
    -------
    calac.plotting.Series
        The data set.
    """
    (g,) = group_events(pd.read_csv(csv), [min_height_snr], min_s, max_s)
    return plotting.Series(label, g.times_s, g.n_cells)


def write_readme(out: Path, args: argparse.Namespace, series: Sequence[plotting.Series]) -> None:
    """Write README.md of the output folder from the values that made it."""
    ver, commit = code_version()
    lines = [
        "# Half-decay time of calcium events: comparison of data sets",
        "",
        "## What is here",
        "",
        "- `half_decay_compare.png`: one step line per data set, the share (%) of its events "
        f"in each {args.bin_s:g} s bar of half-decay time.",
        "- `README.md`: this file.",
        "",
        "Result:",
        "",
    ]
    for s in series:
        q1, med, q3 = np.percentile(s.times_s, [25, 50, 75])
        lines.append(
            f"- {s.label}: {s.times_s.size} events in {s.n_cells} cells, median "
            f"{med:.2f} s (25-75 % of events: {q1:.2f}-{q3:.2f} s)."
        )
    lines += [
        "",
        "## How it was derived",
        "",
        "Each data set is an `events.csv` table of clear events written by `calac-half-decay`",
        "(the README beside each table gives its event rules). Only the events with a height",
        f"of at least {args.min_height_snr:g} x noise and a half-decay time from {args.min_s:g} to "
        f"{args.max_s:g} s are used. Each line is divided by the number of events of its data",
        "set, so it adds up to 100 % and data sets of different sizes can be compared.",
        "",
        "## Parameters",
        "",
        "| Parameter | Value | Unit |",
        "|---|---|---|",
        f"| min_height_snr | {args.min_height_snr:g} | x noise |",
        f"| min_s, max_s | {args.min_s:g}, {args.max_s:g} | s |",
        f"| bar width | {args.bin_s:g} | s |",
        "",
        "## Source data",
        "",
    ]
    lines += [
        f"- {s.label}: `{relative_path(csv, out)}`"
        for s, csv in zip(series, args.events, strict=True)
    ]
    lines += [
        "",
        "## How it was made",
        "",
        f"`calac-half-decay-compare` from calac-tools {ver}, commit `{commit}`, on "
        f"{datetime.date.today().isoformat()}.",
        "",
    ]
    (out / "README.md").write_text("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    """Command-line options of ``calac-half-decay-compare``."""
    ap = argparse.ArgumentParser(
        prog="calac-half-decay-compare",
        description="Compare the half-decay times of several data sets.",
    )
    ap.add_argument("--events", nargs="+", required=True, help="events.csv of calac-half-decay")
    ap.add_argument("--labels", nargs="+", required=True, help="one label per events table")
    ap.add_argument("--out", required=True, help="new output folder (must not exist)")
    ap.add_argument(
        "--min-height-snr", type=float, required=True, help="minimum event height, x noise"
    )
    ap.add_argument(
        "--min-s", type=float, required=True, help="shortest half-decay time counted, s"
    )
    ap.add_argument("--max-s", type=float, required=True, help="longest half-decay time counted, s")
    ap.add_argument("--bin-s", type=float, default=0.5, help="bar width, s")
    ap.add_argument(
        "--ref-line",
        nargs=2,
        action="append",
        default=[],
        metavar=("S", "LABEL"),
        help="a reference half-decay time drawn as a dashed line",
    )
    ap.add_argument("--source-label", default="", help="data source text for the figure subtitle")
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    """Run ``calac-half-decay-compare``."""
    args = build_parser().parse_args(argv)
    if len(args.labels) != len(args.events):
        raise SystemExit("give one label per events table")
    if len(args.events) > len(plotting.SERIES):
        raise SystemExit(f"at most {len(plotting.SERIES)} data sets")
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists: refusing to overwrite")
    series = [
        load_series(csv, label, args.min_height_snr, args.min_s, args.max_s)
        for csv, label in zip(args.events, args.labels, strict=True)
    ]
    empty = [s.label for s in series if s.times_s.size == 0]
    if empty:
        raise SystemExit(f"no events inside the limits: {', '.join(empty)}")
    out.mkdir(parents=True)
    selection = (
        f"Events of at least {args.min_height_snr:g} x noise, {args.min_s:g}-{args.max_s:g} s."
    )
    plotting.compare(
        series,
        out / "half_decay_compare.png",
        x_range=(args.min_s, args.max_s),
        bin_s=args.bin_s,
        note=f"{selection} {args.source_label}".strip(),
        ref_lines=[plotting.RefLine(float(s), lab) for s, lab in args.ref_line],
    )
    write_readme(out, args, series)
    for s in series:
        print(
            f"{s.label}: {s.times_s.size} events, {s.n_cells} cells, "
            f"median {np.median(s.times_s):.3f} s"
        )
    print(f"-> {out}")
