"""Figures of half-decay times.

Uses matplotlib's object interface (no pyplot state), so it works without a
display and does not change the caller's backend.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")  # fixed order, colour-blind checked
INK = "#191919"
INK_2 = "#666666"
BAND = "#efefef"
TITLE = "How long does a calcium event take to fall to half its height?"
DEFINITION = "Half-decay time = time from the peak to 50 % of the peak height."


@dataclass(frozen=True)
class RefLine:
    """A reference half-decay time, drawn as a dashed line.

    Parameters
    ----------
    s
        Half-decay time, seconds.
    label
        Text next to the line.
    """

    s: float
    label: str


@dataclass(frozen=True)
class Series:
    """Half-decay times of one data set.

    Parameters
    ----------
    label
        Name of the data set.
    times_s
        Half-decay times, seconds.
    n_cells
        Number of cells the events come from.
    """

    label: str
    times_s: NDArray[np.floating]
    n_cells: int


def _style(ax: Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2)
    ax.grid(axis="y", color=BAND, linewidth=0.8, zorder=1)


def _ref_lines(ax: Axes, ref_lines: Sequence[RefLine]) -> None:
    for r in ref_lines:
        ax.axvline(r.s, color=INK_2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=2)
        ax.text(
            r.s - 0.06,
            0.98,
            f"{r.label}: {r.s:g} s",
            transform=ax.get_xaxis_transform(),
            ha="right",
            va="top",
            fontsize=8.5,
            color=INK_2,
        )


def _save(fig: Figure, ax: Axes, subtitle: str, out_png: Path) -> None:
    fig.suptitle(TITLE, x=0.06, ha="left", fontsize=12, color=INK)
    ax.set_title(subtitle, loc="left", fontsize=8.5, color=INK_2)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)


def histogram(
    series: Series,
    out_png: Path,
    *,
    x_range: tuple[float, float],
    bin_s: float,
    note: str = "",
    ref_lines: Sequence[RefLine] = (),
) -> None:
    """Bar histogram of the half-decay times of one data set, with its median.

    Parameters
    ----------
    series
        The data set.
    out_png
        Output PNG file.
    x_range
        ``(low, high)`` of the x axis, seconds. Times outside are drawn in the
        first or the last bar.
    bin_s
        Bar width, seconds.
    note
        Second line of the subtitle (for example the data source).
    ref_lines
        Reference half-decay times.
    """
    lo, hi = x_range
    bins = np.arange(lo, hi + bin_s / 2, bin_s)
    med = float(np.median(series.times_s))
    fig = Figure(figsize=(8, 4.6))
    ax = fig.add_subplot()
    ax.hist(
        np.clip(series.times_s, lo, hi),
        bins=bins.tolist(),
        color=SERIES[0],
        edgecolor="white",
        linewidth=1.5,
        zorder=2,
    )
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.axvline(med, color=INK, linewidth=1.5, zorder=3)
    ax.text(
        med + 0.06,
        0.98,
        f"median: {med:.2f} s",
        transform=ax.get_xaxis_transform(),
        ha="left",
        va="top",
        fontsize=8.5,
        color=INK,
    )
    _ref_lines(ax, ref_lines)
    ax.set_xlim(lo, hi)
    ax.set_xlabel("Half-decay time (s)")
    ax.set_ylabel(f"Events (per {bin_s:g} s bar)")
    _style(ax)
    head = f"{DEFINITION} {series.label}: {series.times_s.size} events in {series.n_cells} cells."
    _save(fig, ax, f"{head}\n{note}" if note else head, out_png)


def compare(
    series: Sequence[Series],
    out_png: Path,
    *,
    x_range: tuple[float, float],
    bin_s: float,
    note: str = "",
    ref_lines: Sequence[RefLine] = (),
) -> None:
    """Step lines of several data sets, each as the share (%) of its events per bar.

    Parameters
    ----------
    series
        The data sets, at most ``len(SERIES)``.
    out_png
        Output PNG file.
    x_range
        ``(low, high)`` of the x axis, seconds. Times outside are drawn in the
        first or the last bar.
    bin_s
        Bar width, seconds.
    note
        Second line of the subtitle (for example the data source).
    ref_lines
        Reference half-decay times.
    """
    if len(series) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} data sets")
    lo, hi = x_range
    bins = np.arange(lo, hi + bin_s / 2, bin_s)
    fig = Figure(figsize=(8, 4.8))
    ax = fig.add_subplot()
    for colour, s in zip(SERIES[: len(series)], series, strict=True):
        counts, _ = np.histogram(np.clip(s.times_s, lo, hi), bins=bins)
        med = float(np.median(s.times_s))
        ax.stairs(
            100.0 * counts / s.times_s.size,
            bins,
            color=colour,
            linewidth=2.2,
            zorder=3,
            label=f"{s.label}: median {med:.2f} s ({s.times_s.size} events, {s.n_cells} cells)",
        )
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    _ref_lines(ax, ref_lines)
    ax.set_xlim(lo, hi)
    ax.set_xlabel("Half-decay time (s)")
    ax.set_ylabel("Events (% of each data set)")
    ax.legend(loc="upper right", fontsize=8.5, frameon=False, bbox_to_anchor=(1.0, 0.88))
    _style(ax)
    head = f"{DEFINITION} Bars of {bin_s:g} s."
    _save(fig, ax, f"{head}\n{note}" if note else head, out_png)
