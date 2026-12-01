"""Check that CSV exports preserve the numeric HDF5 dataset contract."""

import h5py
import numpy as np
import pytest

from faultmap.data_processing import csv_to_h5


def test_csv_to_h5_exports_numeric_data(tmp_path):
    """Keep the scenario dataset and omit the CSV header and time column."""
    csv_path = tmp_path / "raw.csv"
    csv_path.write_text("time,x,y\n0,1.5,2\n1,3,4.5\n", encoding="utf-8")

    data_path = csv_to_h5(tmp_path, csv_path, "scenario", "case")

    assert data_path == tmp_path / "data" / "case"
    with h5py.File(data_path / "scenario.h5", "r") as h5file:
        assert list(h5file) == ["scenario"]
        np.testing.assert_array_equal(h5file["scenario"][:], [[1.5, 2], [3, 4.5]])
        assert h5file["scenario"].dtype == np.dtype("float64")


@pytest.mark.parametrize("overwrite", [False, True])
def test_csv_to_h5_respects_overwrite(tmp_path, overwrite):
    """Preserve existing output unless an overwrite is requested."""
    csv_path = tmp_path / "raw.csv"
    csv_path.write_text("time,x\n0,1\n1,2\n", encoding="utf-8")
    data_path = csv_to_h5(tmp_path, csv_path, "scenario", "case", overwrite=False)
    csv_path.write_text("time,x\n0,3\n1,4\n", encoding="utf-8")

    csv_to_h5(tmp_path, csv_path, "scenario", "case", overwrite=overwrite)

    expected = [[3], [4]] if overwrite else [[1], [2]]
    with h5py.File(data_path / "scenario.h5", "r") as h5file:
        np.testing.assert_array_equal(h5file["scenario"][:], expected)
