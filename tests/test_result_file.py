import h5py
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from pandas.testing import assert_frame_equal, assert_series_equal

import rectanglepy
from rectanglepy.pp import RectangleSignatureResult
from rectanglepy.result_file import _SIGNATURE_FIELDS


@pytest.fixture(scope="module")
def rectangle_run():
    sc_data, annotations, bulks = rectanglepy.load_tutorial_data()
    adata = AnnData(sc_data.iloc[:, :2000], obs=annotations.to_frame(name="cell_type"))
    estimations, signatures = rectanglepy.rectangle(adata, bulks, n_cpus=1)
    return estimations, signatures, bulks


@pytest.fixture
def path(tmp_path):
    return tmp_path / "result.rect.h5"


def assert_same_value(actual, expected, name):
    if expected is None:
        assert actual is None, name
    elif isinstance(expected, pd.DataFrame):
        assert_frame_equal(actual, expected, check_index_type=False, check_column_type=False, obj=name)
    elif isinstance(expected, pd.Series):
        assert_series_equal(actual, expected, check_index_type=False, check_names=False, obj=name)
    elif isinstance(expected, dict):
        assert actual == {k: list(v) for k, v in expected.items()}, name
    else:  # label lists: mixed int/str lists come back as strings
        assert [str(x) for x in actual] == [str(x) for x in expected], name


def test_rectangle_records_parameters(rectangle_run):
    _, signatures, _ = rectangle_run
    assert signatures.parameters["cell_type_col"] == "cell_type"
    assert signatures.parameters["p"] == 0.015
    assert signatures.parameters["n_cpus"] == 1
    assert signatures.parameters["advanced_parameters"] == {"number_of_bootstraps": 20, "grid_search_split_size": 50}


def test_round_trip(rectangle_run, path):
    estimations, signatures, _ = rectangle_run
    rectanglepy.write_result(path, estimations, signatures)
    read_estimations, read_signatures = rectanglepy.read_result(path)

    assert_frame_equal(read_estimations, estimations, check_index_type=False, check_column_type=False)
    assert isinstance(read_signatures, RectangleSignatureResult)
    for attribute, _, _ in _SIGNATURE_FIELDS:
        assert_same_value(getattr(read_signatures, attribute), getattr(signatures, attribute), attribute)
    assert read_signatures.parameters == signatures.parameters


def test_read_signatures_give_the_same_deconvolution(rectangle_run, path):
    estimations, signatures, bulks = rectangle_run
    rectanglepy.write_result(path, estimations, signatures)
    _, read_signatures = rectanglepy.read_result(path)

    expected, expected_err = rectanglepy.tl.deconvolution(signatures, bulks, n_cpus=1)
    actual, actual_err = rectanglepy.tl.deconvolution(read_signatures, bulks, n_cpus=1)
    assert_frame_equal(actual, expected, check_column_type=False)
    assert_frame_equal(actual_err, expected_err, check_column_type=False)


def test_without_signature(rectangle_run, path):
    estimations, signatures, _ = rectangle_run
    rectanglepy.write_result(path, estimations, signatures, include_signature=False)

    with h5py.File(path) as f:
        assert set(f) == {"estimations", "parameters"}
    read_estimations, read_signatures = rectanglepy.read_result(path)
    assert_frame_equal(read_estimations, estimations, check_index_type=False, check_column_type=False)
    assert read_signatures is None


def test_estimations_only(path):
    estimations = pd.DataFrame({"T cells": [0.4, 0.7], "Unknown": [0.6, 0.3]}, index=["S1", "S2"])
    rectanglepy.write_result(path, estimations)
    read_estimations, read_signatures = rectanglepy.read_result(path)
    assert_frame_equal(read_estimations, estimations, check_index_type=False, check_column_type=False)
    assert read_signatures is None


def test_awkward_labels_and_values(path):
    cell_types = ["CD4+/CD8+ T", "Mono/Macro", "NK ünïcode"]
    genes = ["GENE_A", "GENE/B", "GENE_A"]  # repeated and with a slash
    estimations = pd.DataFrame(np.full((2, 3), 1 / 3), index=[101, 102], columns=cell_types)
    signatures = RectangleSignatureResult(
        signature_genes=pd.Series(["GENE_A", "GENE/B"]),
        bias_factors=pd.Series([1.0, 1.5, 2.0], index=cell_types),
        pseudobulk_sig_cpm=pd.DataFrame(np.arange(6.0).reshape(2, 3), index=["GENE_A", "GENE/B"], columns=cell_types),
        marker_genes_per_cell_type={"CD4+/CD8+ T": ["GENE_A"], "Mono/Macro": [], "NK ünïcode": ["GENE/B", "GENE_A"]},
        optimization_result=pd.DataFrame({"p": [0.01, 0.02], "lfc": [1.5, 2.0]}, index=[1, 0]),
        cluster_assignments=[np.int32(1), np.int32(1), "NK ünïcode"],
        unkn_bulk_err=pd.DataFrame([[0.1, np.nan, -0.2], [0.0, 1.0, 2.0]], index=[101, 102], columns=genes),
        parameters={"p": np.float64(0.015), "layer": None, "nested": {"a": [1, 2]}},
    )
    rectanglepy.write_result(path, estimations, signatures)
    read_estimations, read_signatures = rectanglepy.read_result(path)

    assert_frame_equal(read_estimations, estimations)
    for attribute, _, _ in _SIGNATURE_FIELDS:
        assert_same_value(getattr(read_signatures, attribute), getattr(signatures, attribute), attribute)
    assert read_signatures.assignments == ["1", "1", "NK ünïcode"]
    assert read_signatures.parameters == {"p": 0.015, "layer": None, "nested": {"a": [1, 2]}}


def test_integer_labels_stay_integers(path):
    estimations = pd.DataFrame({"B": [1.0]}, index=[7])
    signatures = RectangleSignatureResult(
        signature_genes=pd.Series(["G"]),
        bias_factors=pd.Series([1.0], index=["B"]),
        pseudobulk_sig_cpm=pd.DataFrame({"B": [1.0]}, index=["G"]),
        marker_genes_per_cell_type={"B": ["G"]},
        cluster_assignments=[np.int32(3), 4],
    )
    rectanglepy.write_result(path, estimations, signatures)
    read_estimations, read_signatures = rectanglepy.read_result(path)
    assert read_estimations.index.tolist() == [7]
    assert read_signatures.assignments == [3, 4]


def test_file_layout_is_plain_hdf5(path):
    estimations = pd.DataFrame({"B": [0.25], "Unknown": [0.75]}, index=["S1"])
    rectanglepy.write_result(path, estimations)

    with h5py.File(path) as f:
        assert f.attrs["format"] == "rectangle-result"
        assert f.attrs["format_version"] == "1"
        assert f.attrs["rectanglepy_version"] == rectanglepy.__version__
        group = f["estimations"]
        assert group.attrs["encoding"] == "matrix"
        assert group["rows"].asstr()[()].tolist() == ["S1"]
        assert group["columns"].asstr()[()].tolist() == ["B", "Unknown"]
        np.testing.assert_array_equal(group["values"][()], [[0.25, 0.75]])


def test_rejects_other_hdf5_files(path):
    with h5py.File(path, "w") as f:
        f["x"] = [1, 2, 3]
    with pytest.raises(ValueError, match="not a Rectangle result file"):
        rectanglepy.read_result(path)


def test_rejects_newer_format_version(path):
    rectanglepy.write_result(path, pd.DataFrame({"B": [1.0]}, index=["S1"]))
    with h5py.File(path, "r+") as f:
        f.attrs["format_version"] = "2"
    with pytest.raises(ValueError, match="format version '2'.*update rectanglepy"):
        rectanglepy.read_result(path)


def test_rejects_non_numeric_estimations(path):
    with pytest.raises(TypeError, match="only numeric"):
        rectanglepy.write_result(path, pd.DataFrame({"B": ["high"]}, index=["S1"]))
