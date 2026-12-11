"""Half-decay time of clear calcium events in fluorescence traces.

The half-decay time of an event is the time from its peak to the moment the
trace has fallen to 50 % of the peak height above baseline. It is measured
directly on the trace, with linear interpolation between the two frames that
cross the 50 % level. No curve is fitted.

An event is kept only if it is clear:

1. strong: peak height above baseline >= ``min_height_snr`` x noise
   (``min_snr`` when ``min_height_snr`` is None);
2. clear rise: the peak is >= ``min_snr`` x noise above the lowest value
   before it, back to the last frame higher than the peak (a noise bump on
   the tail of an earlier event is not a new event);
3. isolated: from the peak to the 50 % crossing, the trace does not go above
   the peak, and it does not rise again by >= ``min_snr`` x noise from its
   lowest value so far (a second event during the fall makes the fall slow);
4. complete: the 50 % crossing happens before the last frame.

The baseline is a low percentile of the trace (the resting level): of the
whole trace, or, with ``baseline_window``, of a running window centred on
each frame, so a resting level that drifts over a long recording is followed.
Heights and the 50 % level use the baseline at the peak frame. The noise is a
robust standard deviation of the frame-to-frame changes, so slow calcium
events add little to it.

Limits of the method: the percentile baseline assumes that a cell rests most
of the time; the noise estimate assumes noise that changes from frame to
frame; with slow frames the result depends on the interpolation between
frames.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import percentile_filter

MAD_TO_SD = 1.4826  # median absolute deviation -> standard deviation, normal noise

EVENT_COLUMNS = [
    "cell_id",
    "peak_frame",
    "peak",
    "baseline",
    "noise",
    "height",
    "half_decay_frames",
    "half_decay_s",
]


@dataclass(frozen=True)
class EventRules:
    """Rules that decide which events are clear.

    Parameters
    ----------
    baseline_percentile
        Percentile of the trace taken as its resting level.
    min_snr
        Minimum rise before the peak and minimum new rise during the fall, in
        units of noise; also the minimum peak height when ``min_height_snr``
        is None.
    min_height_snr
        Minimum peak height above baseline, in units of noise, or None. A
        higher value keeps only strong events without making the rise rules
        looser.
    baseline_window
        Length in frames of the running window for the baseline, or None for
        one baseline for the whole trace. A trace not longer than the window
        gets one baseline.
    """

    baseline_percentile: float = 8.0
    min_snr: float = 5.0
    min_height_snr: float | None = None
    baseline_window: int | None = None

    @property
    def height_snr(self) -> float:
        """Minimum peak height in units of noise."""
        return self.min_snr if self.min_height_snr is None else self.min_height_snr


@dataclass(frozen=True)
class ClearEvent:
    """One clear event of a trace.

    Parameters
    ----------
    peak_frame
        Frame of the peak.
    peak
        Trace value at the peak.
    baseline
        Baseline at the peak frame.
    noise
        Noise of the trace.
    height
        ``peak - baseline``.
    half_decay_frames
        Frames from the peak to the 50 % crossing (interpolated).
    """

    peak_frame: int
    peak: float
    baseline: float
    noise: float
    height: float
    half_decay_frames: float


def trace_baseline(
    trace: ArrayLike, percentile: float, window: int | None = None
) -> NDArray[np.float64]:
    """Resting level of a trace, one value per frame.

    Parameters
    ----------
    trace
        1-D trace, one value per frame.
    percentile
        Percentile taken as the resting level.
    window
        None, or a window not shorter than the trace: the percentile of the
        whole trace. Otherwise the percentile in a running window of
        ``window`` frames centred on each frame (edges: the end values repeat).

    Returns
    -------
    numpy.ndarray
        Baseline for each frame.
    """
    f = np.asarray(trace, dtype=np.float64)
    if window is None or f.size <= window:
        return np.full(f.size, np.percentile(f, percentile))
    return np.asarray(percentile_filter(f, percentile, size=int(window), mode="nearest"))


def trace_noise(trace: ArrayLike) -> float:
    """Noise of a trace: robust SD of its frame-to-frame changes / sqrt(2).

    The change between two frames holds the noise of both frames, hence the
    division by sqrt(2). The median absolute deviation ignores the few large
    changes at event rises.

    Parameters
    ----------
    trace
        1-D trace, one value per frame.

    Returns
    -------
    float
        Standard deviation of the noise of one frame.
    """
    d = np.diff(np.asarray(trace, dtype=np.float64))
    mad = np.median(np.abs(d - np.median(d)))
    return float(MAD_TO_SD * mad / np.sqrt(2.0))


def _rise_before(f: NDArray[np.float64], p: int) -> float:
    """Rise of the peak at ``p`` above the lowest value before it.

    The search goes back to the last frame higher than the peak.
    """
    foot = f[p]
    for k in range(p - 1, -1, -1):
        if f[k] > f[p]:
            break
        foot = min(foot, f[k])
    return float(f[p] - foot)


def _half_crossing(f: NDArray[np.float64], p: int, half: float, rise: float) -> int | None:
    """First frame after ``p`` below ``half``, or None if a new rise comes first.

    A new rise is a frame above the peak, or a frame ``rise`` or more above the
    lowest value since the peak. None also means the trace ends first.
    """
    lowest = f[p]
    for j in range(p + 1, f.size):
        if f[j] > f[p] or f[j] - lowest >= rise:
            return None
        if f[j] < half:
            return j
        lowest = min(lowest, f[j])
    return None


def find_clear_events(trace: ArrayLike, rules: EventRules | None = None) -> list[ClearEvent]:
    """Find the clear events of one trace and measure their half-decay time.

    Parameters
    ----------
    trace
        1-D trace, one value per frame. A trace with a non-finite value gives
        no events.
    rules
        Event rules; the defaults of `EventRules` when None.

    Returns
    -------
    list of ClearEvent
        One entry per kept event, in frame order.
    """
    rules = rules or EventRules()
    f = np.asarray(trace, dtype=np.float64)
    if f.ndim != 1:
        raise ValueError(f"trace must be 1-D, got shape {f.shape}")
    if f.size < 3 or not np.all(np.isfinite(f)):
        return []
    noise = trace_noise(f)
    if not noise > 0:
        return []
    base_t = trace_baseline(f, rules.baseline_percentile, rules.baseline_window)
    events = []
    for p in range(1, f.size - 1):
        if not (f[p] >= f[p - 1] and f[p] > f[p + 1]):
            continue  # not a local maximum
        base = float(base_t[p])
        height = float(f[p] - base)
        if height < rules.height_snr * noise:
            continue  # not strong
        if _rise_before(f, p) < rules.min_snr * noise:
            continue  # no clear rise
        half = base + 0.5 * height
        j = _half_crossing(f, p, half, rules.min_snr * noise)
        if j is None:
            continue  # not isolated, or not complete
        frac = (f[j - 1] - half) / (f[j - 1] - f[j])  # 0..1 between frames j-1 and j
        events.append(
            ClearEvent(
                peak_frame=p,
                peak=float(f[p]),
                baseline=base,
                noise=noise,
                height=height,
                half_decay_frames=float(j - 1 + frac - p),
            )
        )
    return events


def measure_traces(
    traces: ArrayLike, cell_ids: ArrayLike, frame_s: float, rules: EventRules | None = None
) -> pd.DataFrame:
    """Clear events of many traces, as a table.

    Parameters
    ----------
    traces
        2-D array (n_cells, n_frames).
    cell_ids
        Cell id of each row of ``traces``.
    frame_s
        Time between two frames, in seconds.
    rules
        Event rules; the defaults of `EventRules` when None.

    Returns
    -------
    pandas.DataFrame
        One row per clear event, columns `EVENT_COLUMNS`.
    """
    x = np.asarray(traces)
    ids = np.asarray(cell_ids)
    if x.ndim != 2 or x.shape[0] != ids.size:
        raise ValueError(f"traces {x.shape} and cell_ids {ids.shape} do not match")
    rows = [
        dict(cell_id=int(cid), **asdict(ev), half_decay_s=ev.half_decay_frames * frame_s)
        for cid, tr in zip(ids, x, strict=True)
        for ev in find_clear_events(tr, rules)
    ]
    table: pd.DataFrame = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    return table


@dataclass(frozen=True)
class EventGroup:
    """Events at or above one minimum height, inside the time window.

    Parameters
    ----------
    min_height_snr
        Minimum height in units of noise, or None for all events.
    times_s
        Half-decay times inside the window, seconds.
    n_cells
        Number of cells these events come from.
    n_below, n_above
        Events of this height left out below and above the time window.
    """

    min_height_snr: float | None
    times_s: NDArray[np.float64]
    n_cells: int
    n_below: int
    n_above: int

    @property
    def name(self) -> str:
        """Plain name for a report."""
        if self.min_height_snr is None:
            return "all events"
        return f"events >= {self.min_height_snr:g} x noise"


def group_events(
    events: pd.DataFrame,
    min_heights: Sequence[float],
    min_s: float | None = None,
    max_s: float | None = None,
) -> list[EventGroup]:
    """Split an events table into one group per minimum height.

    Parameters
    ----------
    events
        Table with the columns `EVENT_COLUMNS`.
    min_heights
        Minimum heights in units of noise; empty for one group of all events.
    min_s, max_s
        Time window for the half-decay times, seconds; None for no limit.

    Returns
    -------
    list of EventGroup
        One group per minimum height, in the given order.
    """
    snr = (events["height"] / events["noise"]).to_numpy()
    t = events["half_decay_s"].to_numpy(dtype=np.float64)
    cid = events["cell_id"].to_numpy()
    lo = -np.inf if min_s is None else min_s
    hi = np.inf if max_s is None else max_s
    heights: list[float | None] = list(min_heights) or [None]
    groups = []
    for m in heights:
        g = np.ones(t.size, dtype=bool) if m is None else snr >= m
        keep = g & (t >= lo) & (t <= hi)
        groups.append(
            EventGroup(
                m,
                t[keep],
                len(set(cid[keep])),
                int((g & (t < lo)).sum()),
                int((g & (t > hi)).sum()),
            )
        )
    return groups
