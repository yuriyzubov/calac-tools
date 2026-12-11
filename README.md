# calac-tools

Tools to measure calcium activity in fluorescence traces.

## Install

```
pip install calac-tools            # from PyPI
pip install -e ".[dev]"            # from a source checkout, with test and lint tools
```

## Half-decay time of calcium events

The half-decay time of an event is the time from its peak to the moment the trace has fallen
to 50 % of the peak height above baseline. `calac.half_decay` finds the clear events of a
trace and measures this time directly, with linear interpolation between frames; no curve is
fitted. An event is clear when it is:

1. strong: height at least `min_height_snr` x noise above the baseline;
2. a clear rise: at least `min_snr` x noise above the lowest value before the peak;
3. isolated: no new rise before the 50 % crossing;
4. complete: the crossing happens before the last frame.

The baseline is a low percentile of the trace, of the whole trace or of a running window
(for long recordings with a drifting resting level). The noise is a robust standard deviation
of the frame-to-frame changes.

```python
from calac.half_decay import EventRules, find_clear_events, measure_traces

events = find_clear_events(trace, EventRules(min_height_snr=10))   # one trace
table = measure_traces(traces, cell_ids, frame_s=0.5)              # (n_cells, n_frames)
```

### Commands

`calac-half-decay` reads traces, measures every cell (or the cells of a CSV list) and writes
`events.csv`, a histogram and a `README.md` with every parameter into a new folder.

```
calac-half-decay --traces traces.npy --frame-s 0.5 --out out/ \
    --min-height-snr 10 --min-s 1 --max-s 8 --baseline-window 600
```

Inputs: a `.npy` array (n_cells, n_frames), or a zarr store with `cell_ids` and either
`time_components` (n_cells, n_frames) or `traces` (n_frames, n_cells).

`calac-half-decay-compare` draws the half-decay times of several `events.csv` tables in one
figure, each as the share of its own events.

```
calac-half-decay-compare --events a/events.csv b/events.csv --labels A B \
    --min-height-snr 10 --min-s 1 --max-s 8 --out compare/
```

### Limits of the method

- The percentile baseline assumes that a cell rests most of the time. For a cell that is
  active most of the time, the baseline is too high.
- The noise estimate assumes noise that changes from frame to frame. Slow noise is
  underestimated.
- With slow frames (about 1 s), the result depends on the interpolation between frames.
- Falls within one frame are too fast for calcium sensors; they often come from artifacts.
  Use `--min-s` to leave them out of the numbers.

## Development

The folder `alias/` holds the package `calac`, which only installs `calac-tools`.

```
pytest
ruff check src tests
mypy
```

## License

BSD 3-Clause, see [LICENSE](https://github.com/yuriyzubov/calac-tools/blob/main/LICENSE).
