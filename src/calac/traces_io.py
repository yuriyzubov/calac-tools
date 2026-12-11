"""Read fluorescence traces from disk.

Supported inputs:

- a zarr store (zarr v2 or v3) with an array ``cell_ids`` (n_cells,) and
  either ``time_components`` (n_cells, n_frames) or ``traces``
  (n_frames, n_cells);
- a ``.npy`` file with an array (n_cells, n_frames); the cell ids are the row
  numbers 0 .. n_cells - 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import zarr
from numpy.typing import NDArray


@dataclass(frozen=True)
class Traces:
    """Traces of a set of cells.

    Parameters
    ----------
    cell_ids
        Id of each cell, (n_cells,).
    values
        Traces, (n_cells, n_frames).
    source
        What was read, for a report: the array name inside a zarr store, or
        ``"npy"``.
    """

    cell_ids: NDArray[np.int64]
    values: NDArray[np.floating]
    source: str


def read_cell_list(csv: str | Path, column: str = "cell_id") -> NDArray[np.int64]:
    """Cell ids from one column of a CSV file.

    Parameters
    ----------
    csv
        CSV file.
    column
        Name of the column with the cell ids.

    Returns
    -------
    numpy.ndarray
        The cell ids, in file order.
    """
    ids: NDArray[np.int64] = pd.read_csv(csv)[column].to_numpy(dtype=np.int64)
    return ids


def load_traces(path: str | Path, cells: NDArray[np.int64] | None = None) -> Traces:
    """Read the traces of all cells, or of the cells listed in ``cells``.

    Parameters
    ----------
    path
        A zarr store or a ``.npy`` file (see the module docstring).
    cells
        Cell ids to read, or None for all cells. The result keeps this order.

    Returns
    -------
    Traces
        The cell ids and their traces.

    Raises
    ------
    ValueError
        If a cell of ``cells`` is not in the input, or the input has an
        unknown layout.
    """
    path = Path(path)
    if path.suffix == ".npy":
        values = np.load(path, mmap_mode="r")
        if values.ndim != 2:
            raise ValueError(f"{path}: expected (n_cells, n_frames), got {values.shape}")
        ids = np.arange(values.shape[0], dtype=np.int64)
        rows = _rows_of(ids, cells, path)
        return Traces(ids[rows], np.asarray(values[rows]), "npy")

    store = zarr.open_group(str(path), mode="r")
    ids = np.asarray(_array(store, "cell_ids", path)[:], dtype=np.int64)
    rows = _rows_of(ids, cells, path)
    order = np.argsort(rows)  # read in store order, then restore the requested order
    if "time_components" in store:  # (n_cells, n_frames)
        name = "time_components"
        arr = _array(store, name, path)
        got = np.asarray(arr.get_orthogonal_selection((rows[order], slice(None))))
    elif "traces" in store:  # (n_frames, n_cells)
        name = "traces"
        arr = _array(store, name, path)
        got = np.asarray(arr.get_orthogonal_selection((slice(None), rows[order]))).T
    else:
        raise ValueError(f"{path} has neither time_components nor traces")
    values = np.empty_like(got)
    values[order] = got
    return Traces(ids[rows], values, name)


def _array(store: zarr.Group, name: str, path: Path) -> zarr.Array[Any]:
    """Array ``name`` of a zarr group; ValueError if it is missing or a group."""
    node = store.get(name)
    if not isinstance(node, zarr.Array):
        raise ValueError(f"{path}: {name} is not an array")
    return node


def _rows_of(
    ids: NDArray[np.int64], cells: NDArray[np.int64] | None, path: Path
) -> NDArray[np.intp]:
    """Row of each requested cell in ``ids``; all rows when ``cells`` is None."""
    if cells is None:
        return np.arange(ids.size)
    rows = pd.Index(ids).get_indexer(pd.Index(cells))
    missing = int((rows < 0).sum())
    if missing:
        raise ValueError(f"{missing} of the requested cells are not in {path}")
    return np.asarray(rows)
