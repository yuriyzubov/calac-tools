"""Both commands from start to end on synthetic traces."""

import re

import numpy as np
import pandas as pd
import pytest

from calac import half_decay_cli, half_decay_compare
from synthetic import synthetic_traces

ABS_PATH = re.compile(r"(^|[\s`(])/[A-Za-z]")


def _run(tmp_path, name, *extra):
    np.save(tmp_path / "t.npy", synthetic_traces())
    out = tmp_path / name
    half_decay_cli.main(
        [
            "--traces",
            str(tmp_path / "t.npy"),
            "--frame-s",
            "0.5",
            "--out",
            str(out),
            "--min-height-snr",
            "10",
            "20",
            *extra,
        ]
    )
    return out


def test_half_decay_command(tmp_path):
    out = _run(tmp_path, "out", "--min-s", "0.5", "--max-s", "8", "--ref-line", "1.5", "reference")
    assert {p.name for p in out.iterdir()} == {"events.csv", "half_decay_hist.png", "README.md"}
    events = pd.read_csv(out / "events.csv")
    assert len(events) == 10  # 5 cells with 2 events; the all-NaN cell gives none
    readme = (out / "README.md").read_text()
    assert "1 have a non-finite value" in readme and "events >= 20 x noise" in readme
    assert not ABS_PATH.search(readme)
    with pytest.raises(SystemExit, match="exists"):
        _run(tmp_path, "out")


def test_half_decay_command_with_cell_list(tmp_path):
    (tmp_path / "cells.csv").write_text("cell_id\n1\n3\n")
    out = _run(tmp_path, "out", "--cells", str(tmp_path / "cells.csv"))
    assert sorted(pd.read_csv(out / "events.csv")["cell_id"].unique()) == [1, 3]


def test_compare_command(tmp_path):
    a = _run(tmp_path, "a")
    out = tmp_path / "cmp"
    half_decay_compare.main(
        [
            "--events",
            str(a / "events.csv"),
            str(a / "events.csv"),
            "--labels",
            "A",
            "B",
            "--min-height-snr",
            "10",
            "--min-s",
            "1",
            "--max-s",
            "8",
            "--out",
            str(out),
        ]
    )
    assert (out / "half_decay_compare.png").stat().st_size > 0
    readme = (out / "README.md").read_text()
    assert "- A: 10 events in 5 cells" in readme and not ABS_PATH.search(readme)
    with pytest.raises(SystemExit, match="one label"):
        half_decay_compare.main(
            [
                "--events",
                "x.csv",
                "--labels",
                "A",
                "B",
                "--min-height-snr",
                "10",
                "--min-s",
                "1",
                "--max-s",
                "8",
                "--out",
                str(tmp_path / "z"),
            ]
        )
