"""Reading traces from zarr stores (both layouts) and .npy files."""

from pathlib import Path

import numpy as np
import pytest
import zarr

from calac.traces_io import load_traces, read_cell_list

X = np.arange(12, dtype=np.float32).reshape(3, 4)  # 3 cells, 4 frames
IDS = np.array([7, 3, 9], dtype=np.uint32)


def _store(path: Path, layout: str) -> Path:
    g = zarr.open_group(str(path), mode="w")
    g.create_array("cell_ids", data=IDS)
    if layout == "time_components":
        g.create_array("time_components", data=X)
    else:
        g.create_array("traces", data=X.T.copy())
    return path


@pytest.mark.parametrize("layout", ["time_components", "traces"])
def test_zarr_layouts_and_cell_order(tmp_path, layout):
    store = _store(tmp_path / "t.zarr", layout)
    t = load_traces(store)
    assert t.source == layout and list(t.cell_ids) == [7, 3, 9]
    assert np.array_equal(t.values, X)
    t = load_traces(store, np.array([9, 7]))  # the requested order is kept
    assert list(t.cell_ids) == [9, 7]
    assert np.array_equal(t.values, X[[2, 0]])


def test_npy_and_missing_cells(tmp_path):
    np.save(tmp_path / "t.npy", X)
    t = load_traces(tmp_path / "t.npy", np.array([2, 0]))
    assert t.source == "npy" and list(t.cell_ids) == [2, 0]
    assert np.array_equal(t.values, X[[2, 0]])
    with pytest.raises(ValueError, match="not in"):
        load_traces(tmp_path / "t.npy", np.array([5]))


def test_unknown_zarr_layout(tmp_path):
    g = zarr.open_group(str(tmp_path / "bad.zarr"), mode="w")
    g.create_array("cell_ids", data=IDS)
    with pytest.raises(ValueError, match="neither"):
        load_traces(tmp_path / "bad.zarr")


def test_read_cell_list(tmp_path):
    (tmp_path / "c.csv").write_text("id,x\n5,0\n2,1\n")
    assert list(read_cell_list(tmp_path / "c.csv", "id")) == [5, 2]
