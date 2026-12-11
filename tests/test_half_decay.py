"""Half-decay measure against synthetic traces with a known decay."""

import numpy as np
import pandas as pd
import pytest

from calac.half_decay import (
    EVENT_COLUMNS,
    EventRules,
    find_clear_events,
    group_events,
    measure_traces,
    trace_baseline,
    trace_noise,
)
from synthetic import calcium, synthetic_traces


@pytest.mark.parametrize("tau", [2.0, 4.46, 8.0])
def test_exponential_half_decay(tau):
    # true half-decay = tau ln 2; linear interpolation of a convex fall is a bit late
    rng = np.random.default_rng(0)
    f = 1.0 + calcium(200, [(30, 10.0), (120, 8.0)], tau) + rng.normal(0, 0.05, 200)
    ev = find_clear_events(f)
    assert [e.peak_frame for e in ev] == [30, 120]
    for e in ev:
        assert e.half_decay_frames == pytest.approx(tau * np.log(2), abs=0.06 * tau + 0.1)


def test_noise_estimate():
    rng = np.random.default_rng(1)
    assert trace_noise(rng.normal(0, 2.0, 5000)) == pytest.approx(2.0, rel=0.05)


def test_weak_event_rejected():
    rng = np.random.default_rng(2)
    f = calcium(200, [(50, 0.2)], 4.0) + rng.normal(0, 0.1, 200)
    assert find_clear_events(f, EventRules(min_snr=5)) == []


def test_second_rise_during_fall_rejected():
    f = 1.0 + calcium(100, [(20, 10.0), (22, 10.0)], 6.0)
    f += np.random.default_rng(3).normal(0, 0.05, 100)
    peaks = [e.peak_frame for e in find_clear_events(f)]
    assert 20 not in peaks and 22 in peaks


def test_incomplete_event_rejected():
    f = 1.0 + calcium(100, [(95, 10.0)], 6.0)
    f += np.random.default_rng(4).normal(0, 0.05, 100)
    assert find_clear_events(f) == []


def test_bump_on_tail_rejected():
    # slow decay: noise bumps on the tail are local peaks above baseline, not new events
    for seed in range(20):
        rng = np.random.default_rng(seed)
        f = 1.0 + calcium(200, [(30, 10.0), (120, 8.0)], 8.0) + rng.normal(0, 0.05, 200)
        assert [e.peak_frame for e in find_clear_events(f)] == [30, 120]


def test_min_height_keeps_rise_rules():
    # two events of 30 and 12 x noise: a minimum height of 20 keeps only the first
    rng = np.random.default_rng(5)
    f = 1.0 + calcium(200, [(40, 3.0), (120, 1.2)], 4.0) + rng.normal(0, 0.1, 200)
    assert [e.peak_frame for e in find_clear_events(f)] == [40, 120]
    assert [e.peak_frame for e in find_clear_events(f, EventRules(min_height_snr=20))] == [40]
    # the rise rules stay at min_snr: a second event that rises by about 9 x noise in the fall
    # (frame 44, before the 50 % crossing) still rejects the first event
    g = 1.0 + calcium(200, [(40, 3.0), (44, 1.2)], 6.0) + rng.normal(0, 0.1, 200)
    assert 40 not in [e.peak_frame for e in find_clear_events(g, EventRules(min_height_snr=20))]


def test_running_baseline_matches_direct_percentile():
    rng = np.random.default_rng(6)
    f = rng.normal(0, 1, 1000)
    b = trace_baseline(f, 8, window=101)
    for i in (50, 500, 949):
        assert b[i] == pytest.approx(np.percentile(f[i - 50 : i + 51], 8))
    # a trace not longer than the window gets one baseline
    assert np.all(trace_baseline(f[:100], 8, window=101) == np.percentile(f[:100], 8))


def test_running_baseline_follows_drift():
    # resting level rises by 0.5 over the recording; events of height 1 near the end.
    # Inside one window the drift is small (0.1), as in real recordings; a steep drift
    # puts the 8th percentile of the window below the local level by about
    # slope x 0.42 x window.
    rng = np.random.default_rng(7)
    n = 3000
    f = np.linspace(1.0, 1.5, n) + calcium(n, [(2500, 1.0), (2700, 1.0)], 4.46)
    f += rng.normal(0, 0.02, n)
    rules = EventRules(min_height_snr=10, baseline_window=600)
    ev = find_clear_events(f, rules)
    assert [e.peak_frame for e in ev] == [2500, 2700]
    for e in ev:
        assert e.height == pytest.approx(1.0, abs=0.1)
        assert e.half_decay_frames == pytest.approx(4.46 * np.log(2), abs=0.4)
    # one baseline for the whole trace: the drift is added to the height
    ev1 = find_clear_events(f, EventRules(min_height_snr=10))
    assert all(e.height > 1.3 for e in ev1)


def test_non_finite_and_short_traces_give_no_events():
    f = 1.0 + calcium(100, [(30, 10.0)], 4.0)
    f[50] = np.nan
    assert find_clear_events(f) == []
    assert find_clear_events([1.0, 2.0]) == []
    with pytest.raises(ValueError, match="1-D"):
        find_clear_events(np.ones((3, 3)))


def test_measure_traces_table():
    x = synthetic_traces()
    table = measure_traces(x, np.arange(10, 16), frame_s=0.5)
    assert list(table.columns) == EVENT_COLUMNS
    assert sorted(table["cell_id"].unique()) == [10, 11, 12, 13, 14]  # last cell is all NaN
    assert np.allclose(table["half_decay_s"], table["half_decay_frames"] * 0.5)
    with pytest.raises(ValueError, match="do not match"):
        measure_traces(x, np.arange(3), frame_s=0.5)


def test_group_events_window_and_heights():
    table = pd.DataFrame(
        {
            "cell_id": [1, 1, 2, 3],
            "height": [12.0, 25.0, 30.0, 11.0],
            "noise": [1.0] * 4,
            "half_decay_s": [0.5, 2.0, 3.0, 9.0],
        }
    )
    g10, g20 = group_events(table, [10, 20], min_s=1, max_s=8)
    assert list(g10.times_s) == [2.0, 3.0] and g10.n_cells == 2
    assert (g10.n_below, g10.n_above) == (1, 1)
    assert list(g20.times_s) == [2.0, 3.0] and (g20.n_below, g20.n_above) == (0, 0)
    (g_all,) = group_events(table, [])
    assert g_all.min_height_snr is None and g_all.times_s.size == 4
