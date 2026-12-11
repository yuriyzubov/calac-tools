r"""Command ``calac-half-decay``: half-decay time of clear calcium events.

Reads traces (see `calac.traces_io`), finds the clear events of each trace
(see `calac.half_decay`) and writes into a new output folder:

- ``events.csv``: one row per clear event (columns `calac.half_decay.EVENT_COLUMNS`);
- ``half_decay_hist.png``: histogram of the half-decay times of the first group;
- ``README.md``: what the folder holds and every parameter that made it.

Example::

    calac-half-decay --traces traces.zarr --frame-s 0.5 --out out/ \\
        --min-height-snr 10 20 --min-s 1 --max-s 8 --baseline-window 600

A group is the set of events at or above one minimum height. With several
minimum heights, ``events.csv`` holds the events of the lowest one, the
figure shows the first group, and the README gives the numbers of every
group. ``--min-s``/``--max-s`` limit the half-decay times counted in the
figure and the numbers; ``events.csv`` keeps every event.
"""

from __future__ import annotations

import argparse
import datetime
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from calac import plotting
from calac.half_decay import EVENT_COLUMNS, EventGroup, EventRules, group_events, measure_traces
from calac.provenance import code_version, relative_path
from calac.traces_io import load_traces, read_cell_list

DEFAULT_X_MAX_S = 8.0  # x axis end without --max-s; longer times go into the last bar


def write_readme(
    out: Path,
    args: argparse.Namespace,
    *,
    rules: EventRules,
    events: pd.DataFrame,
    groups: Sequence[EventGroup],
    n_cells: int,
    n_no_trace: int,
    source: str,
) -> None:
    """Write README.md of the output folder from the values that made it."""
    ver, commit = code_version()
    window = args.min_s is not None or args.max_s is not None
    result = []
    for g in groups:
        q1, med, q3 = np.percentile(g.times_s, [25, 50, 75])
        cut = (
            f" Left out by the time window: {g.n_below} below, {g.n_above} above." if window else ""
        )
        result.append(
            f"- {g.name}: {g.times_s.size} events in {g.n_cells} cells, median "
            f"half-decay time {med:.2f} s (25-75 % of events: {q1:.2f}-{q3:.2f} s).{cut}"
        )
    first = groups[0]
    heights = ", ".join(f"{g.min_height_snr:g}" for g in groups if g.min_height_snr is not None)
    cells_src = (
        f"`{relative_path(args.cells, out)}` (column `{args.cell_column}`)"
        if args.cells
        else "all cells of the input"
    )
    lines = [
        "# Half-decay time of clear calcium events",
        "",
        "## What is here",
        "",
        f"- `events.csv`: {len(events)} rows, one per clear event, from "
        f"{events['cell_id'].nunique()} of the {n_cells} cells measured. Columns: "
        + ", ".join(EVENT_COLUMNS)
        + ".",
        f"- `half_decay_hist.png`: histogram of `half_decay_s` of {first.name}, counts per bar.",
        "- `README.md`: this file.",
        "",
        "Result:",
        "",
        *result,
        "",
        "## How it was derived",
        "",
        "For each trace, the baseline (resting level) is a low percentile of the trace"
        + (", in a running window centred on each frame" if rules.baseline_window else "")
        + "; heights use the baseline at the peak frame. The noise is a robust standard deviation",
        "of the frame-to-frame changes, divided by sqrt(2). Each local maximum is a candidate",
        "peak. A candidate is kept as a clear event when:",
        "",
        "1. strong: its height above the baseline is at least `min_height_snr` x noise;",
        "2. clear rise: the peak is at least `min_snr` x noise above the lowest value before it,",
        "   back to the last frame higher than the peak;",
        "3. isolated: before the trace falls below 50 % of the height, it does not go above the",
        "   peak and does not rise again by `min_snr` x noise from its lowest value so far;",
        "4. complete: the 50 % crossing happens before the last frame.",
        "",
        "The half-decay time is the time from the peak frame to the 50 % crossing, with linear",
        "interpolation between the two frames on each side of the 50 % level. No curve is fitted.",
        "Why the rules: in a weak event the 50 % level is only a few noise units below the peak,",
        "so one frame of noise can cross it and the fall looks fast. A second event during the",
        "fall makes the fall look slow. Without the clear-rise rule, a noise bump on the tail of",
        "a slow event counts as a second copy of that event. A cell can give more than one event;",
        "each event counts once.",
    ]
    if window:
        lo = "none" if args.min_s is None else f"{args.min_s:g} s"
        hi = "none" if args.max_s is None else f"{args.max_s:g} s"
        lines += [
            "",
            f"Time window: only half-decay times from {lo} to {hi} count in the figure",
            "and the numbers above; `events.csv` holds every event. A low limit of about one",
            "frame leaves out falls too fast for a calcium sensor. A low limit moves the median",
            "up and a high limit moves it down.",
        ]
    lines += [
        "",
        "## Parameters",
        "",
        "| Parameter | Value | Unit |",
        "|---|---|---|",
        f"| baseline_percentile | {rules.baseline_percentile:g} | percentile of the trace |",
        f"| baseline_window (none = whole trace) | {rules.baseline_window or 'none'} | frames |",
        f"| min_snr (rise before the peak, new rise in the fall) | {rules.min_snr:g} | x noise |",
        f"| min_height_snr | {heights or f'{rules.min_snr:g}'} | x noise |",
        f"| min_s, max_s (time window) | {'none' if args.min_s is None else f'{args.min_s:g}'}, "
        f"{'none' if args.max_s is None else f'{args.max_s:g}'} | s |",
        f"| frame_s (time between frames) | {args.frame_s:g} | s |",
        f"| histogram bar width | {args.bin_s:g} | s |",
        "",
        "## Source data",
        "",
        f"- traces: `{relative_path(args.traces, out)}` ({source})",
        f"- cells measured: {cells_src}, {n_cells} cells"
        + (
            f"; {n_no_trace} have a non-finite value in their trace and give no events"
            if n_no_trace
            else ""
        ),
        "",
        "## How it was made",
        "",
        f"`calac-half-decay` from calac-tools {ver}, commit `{commit}`, on "
        f"{datetime.date.today().isoformat()}.",
        "",
        "## Not verified",
        "",
        "- With slow frames, the result depends on the interpolation between frames. The tests",
        "  with synthetic exponential events recover the true value; real events with a slow",
        "  rise were not tested.",
        "- The event rules were not checked by eye on a sample of kept and rejected events.",
    ]
    (out / "README.md").write_text("\n".join(lines) + "\n")


def build_parser() -> argparse.ArgumentParser:
    """Command-line options of ``calac-half-decay``."""
    ap = argparse.ArgumentParser(
        prog="calac-half-decay", description="Half-decay time of clear calcium events."
    )
    ap.add_argument("--traces", required=True, help="zarr store or .npy file (see calac.traces_io)")
    ap.add_argument("--frame-s", type=float, required=True, help="time between two frames, s")
    ap.add_argument("--out", required=True, help="new output folder (must not exist)")
    ap.add_argument("--cells", default=None, help="CSV with the cell ids to measure (default: all)")
    ap.add_argument("--cell-column", default="cell_id", help="column of --cells with the ids")
    ap.add_argument("--baseline-percentile", type=float, default=EventRules.baseline_percentile)
    ap.add_argument(
        "--baseline-window",
        type=int,
        default=None,
        help="running window for the baseline, frames (default: whole trace)",
    )
    ap.add_argument(
        "--min-snr",
        type=float,
        default=EventRules.min_snr,
        help="minimum rise before the peak and during the fall, x noise",
    )
    ap.add_argument(
        "--min-height-snr",
        type=float,
        nargs="+",
        default=None,
        help="minimum event height, x noise; several values give several groups",
    )
    ap.add_argument("--min-s", type=float, default=None, help="shortest half-decay time counted, s")
    ap.add_argument("--max-s", type=float, default=None, help="longest half-decay time counted, s")
    ap.add_argument("--bin-s", type=float, default=0.5, help="histogram bar width, s")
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
    """Run ``calac-half-decay``."""
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists: refusing to overwrite")
    heights = list(args.min_height_snr or [])
    rules = EventRules(
        baseline_percentile=args.baseline_percentile,
        min_snr=args.min_snr,
        min_height_snr=min(heights) if heights else None,
        baseline_window=args.baseline_window,
    )
    cells = read_cell_list(args.cells, args.cell_column) if args.cells else None
    try:
        traces = load_traces(args.traces, cells)
    except ValueError as err:
        raise SystemExit(str(err)) from err
    n_no_trace = int((~np.isfinite(traces.values).all(axis=1)).sum())
    events = measure_traces(traces.values, traces.cell_ids, args.frame_s, rules)
    groups = group_events(events, heights, args.min_s, args.max_s)
    if any(g.times_s.size == 0 for g in groups):
        raise SystemExit("a group has no clear events")

    out.mkdir(parents=True)
    events.to_csv(out / "events.csv", index=False)
    first = groups[0]
    lo = args.min_s if args.min_s is not None else 0.0
    hi = args.max_s if args.max_s is not None else DEFAULT_X_MAX_S
    plotting.histogram(
        plotting.Series(first.name, first.times_s, first.n_cells),
        out / "half_decay_hist.png",
        x_range=(lo, hi),
        bin_s=args.bin_s,
        note=args.source_label,
        ref_lines=[plotting.RefLine(float(s), lab) for s, lab in args.ref_line],
    )
    write_readme(
        out,
        args,
        rules=rules,
        events=events,
        groups=groups,
        n_cells=traces.cell_ids.size,
        n_no_trace=n_no_trace,
        source=f"`{traces.source}`" if traces.source != "npy" else "numpy array",
    )
    for g in groups:
        print(
            f"{g.name}: {g.times_s.size} events in {g.n_cells}/{traces.cell_ids.size} cells, "
            f"median {np.median(g.times_s):.3f} s (left out {g.n_below} below, {g.n_above} above)"
        )
    print(f"-> {out}")
