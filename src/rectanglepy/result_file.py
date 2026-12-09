# SPDX-License-Identifier: BSD-3-Clause OR LicenseRef-Rectangle-Commercial
"""Saving Rectangle results to an HDF5 file and loading them back.

File layout (format ``rectangle-result``, version 1)::

    result.rect.h5
    ├─ attrs: format="rectangle-result", format_version="1", rectanglepy_version, created
    ├─ estimations     matrix: samples × cell types (+ "Unknown"), the estimated cell fractions
    ├─ parameters      JSON string: the arguments rectangle() was called with (optional)
    └─ signature/      the fields of the RectangleSignatureResult that are set (optional)
       ├─ pseudobulk_sig_cpm, clustered_pseudobulk_sig_cpm,
       │  optimization_result, unkn_gene_corr, unkn_bulk_err       matrix
       ├─ bias_factors, clustered_bias_factors                     vector
       ├─ signature_genes, clustered_signature_genes,
       │  cluster_assignments                                      labels
       └─ marker_genes_per_cell_type, marker_genes_per_cluster     label lists

Each element has an ``encoding`` attribute:

``matrix``
    Group with ``values`` (2-D, numeric), ``rows`` and ``columns`` (labels).
``vector``
    Group with ``values`` (1-D, numeric) and ``index`` (labels).
``labels``
    1-D dataset of UTF-8 strings, or of 64-bit integers if every label is an integer.
    Lists that mix integers and strings are stored as strings.
``label-lists``
    A mapping of names to lists of labels. Group with ``names`` (labels), ``counts``
    (number of labels per name) and ``items`` (all lists concatenated, labels).

The encoding is plain HDF5, so files can be read without rectanglepy (e.g. with h5py or
rhdf5). Labels may contain any character, and matrix rows and columns may repeat.
"""

import json
from datetime import datetime, timezone
from importlib.metadata import version
from os import PathLike

import h5py
import numpy as np
import pandas as pd

from .pp.rectangle_signature import RectangleSignatureResult

FORMAT = "rectangle-result"
FORMAT_VERSION = "1"
SUPPORTED_FORMAT_VERSIONS = {"1"}

_STRING = h5py.string_dtype("utf-8")

# (attribute of RectangleSignatureResult, name in the file and constructor argument, kind)
# The kind selects the writer and reader; "label-series" is stored with the "labels" encoding.
_SIGNATURE_FIELDS = [
    ("signature_genes", "signature_genes", "label-series"),
    ("bias_factors", "bias_factors", "vector"),
    ("pseudobulk_sig_cpm", "pseudobulk_sig_cpm", "matrix"),
    ("marker_genes_per_cell_type", "marker_genes_per_cell_type", "label-lists"),
    ("optimization_result", "optimization_result", "matrix"),
    ("clustered_pseudobulk_sig_cpm", "clustered_pseudobulk_sig_cpm", "matrix"),
    ("clustered_bias_factors", "clustered_bias_factors", "vector"),
    ("marker_genes_per_cluster", "marker_genes_per_cluster", "label-lists"),
    ("clustered_signature_genes", "clustered_signature_genes", "label-series"),
    ("assignments", "cluster_assignments", "labels"),
    ("unkn_gene_corr", "unkn_gene_corr", "matrix"),
    ("unkn_bulk_err", "unkn_bulk_err", "matrix"),
]


def write_result(
    path: str | PathLike,
    estimations: pd.DataFrame,
    signatures: RectangleSignatureResult = None,
    *,
    include_signature: bool = True,
    compression: str | None = "gzip",
) -> None:
    """Save the results of :func:`rectanglepy.rectangle` to an HDF5 file.

    The file can be loaded again with :func:`rectanglepy.read_result`, and uploaded to the
    Rectangle web app. We suggest the extension ``.rect.h5``. An existing file is overwritten.

    Parameters
    ----------
    path
        Where to write the file.
    estimations
        The estimated cell fractions, samples × cell types, as returned by :func:`rectanglepy.rectangle`.
    signatures
        The signature result returned by :func:`rectanglepy.rectangle`. Its ``parameters`` (the arguments
        rectangle was called with) are always saved when present; the rest only with ``include_signature``.
    include_signature
        Whether to save the signature result. Set to False for a small file with only the estimations and
        parameters, e.g. to share the fractions. Note that the signature result contains values derived from
        the bulk samples (``unkn_bulk_err``, ``unkn_gene_corr``); the web app's explorer needs it.
    compression
        HDF5 compression for numeric data: ``"gzip"`` (readable everywhere), ``"lzf"`` (faster, h5py only)
        or None.

    Examples
    --------
    >>> estimations, signatures = rectanglepy.rectangle(adata, bulks)
    >>> rectanglepy.write_result("cohort.rect.h5", estimations, signatures)
    """
    if not isinstance(estimations, pd.DataFrame):
        raise TypeError("estimations must be a DataFrame")
    if signatures is not None and not isinstance(signatures, RectangleSignatureResult):
        raise TypeError("signatures must be a RectangleSignatureResult")

    with h5py.File(path, "w") as f:
        f.attrs["format"] = FORMAT
        f.attrs["format_version"] = FORMAT_VERSION
        f.attrs["rectanglepy_version"] = version("rectanglepy")
        f.attrs["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

        _write_matrix(f, "estimations", estimations, compression)

        parameters = getattr(signatures, "parameters", None)
        if parameters is not None:
            dataset = f.create_dataset("parameters", data=json.dumps(parameters, default=_to_json), dtype=_STRING)
            dataset.attrs["encoding"] = "json"

        if signatures is not None and include_signature:
            group = f.create_group("signature")
            for attribute, key, kind in _SIGNATURE_FIELDS:
                value = getattr(signatures, attribute, None)
                if value is not None:
                    _WRITERS[kind](group, key, value, compression)


def read_result(path: str | PathLike) -> tuple[pd.DataFrame, RectangleSignatureResult | None]:
    """Load results saved with :func:`rectanglepy.write_result`.

    Parameters
    ----------
    path
        The file to read.

    Returns
    -------
    DataFrame : The estimated cell fractions.
    RectangleSignatureResult : The signature result, with the saved ``parameters``; None if the file was written
    without it (``include_signature=False``).

    Examples
    --------
    >>> estimations, signatures = rectanglepy.read_result("cohort.rect.h5")
    >>> more_estimations, _ = rectanglepy.tl.deconvolution(signatures, more_bulks)
    """
    with h5py.File(path, "r") as f:
        file_format = _text(f.attrs.get("format"))
        if file_format != FORMAT:
            raise ValueError(f"{path} is not a Rectangle result file (format attribute: {file_format!r}).")
        file_version = _text(f.attrs.get("format_version"))
        if file_version not in SUPPORTED_FORMAT_VERSIONS:
            raise ValueError(
                f"{path} uses result format version {file_version!r}, which rectanglepy {version('rectanglepy')} "
                "cannot read. Please update rectanglepy."
            )

        estimations = _read_matrix(f["estimations"])
        if "signature" not in f:
            return estimations, None

        parameters = json.loads(f["parameters"].asstr()[()]) if "parameters" in f else None
        group = f["signature"]
        fields = {key: _READERS[kind](group[key]) if key in group else None for _, key, kind in _SIGNATURE_FIELDS}

    return estimations, RectangleSignatureResult(**fields, parameters=parameters)


# Writing


def _write_matrix(parent: h5py.Group, key: str, frame: pd.DataFrame, compression) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{key} must be a DataFrame, not {type(frame).__name__}")
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in frame.dtypes):
        raise TypeError(f"{key}: only numeric tables can be saved")
    values = frame.to_numpy()
    if values.dtype.kind not in "biuf":  # mixed or nullable dtypes
        values = frame.to_numpy(dtype=np.float64, na_value=np.nan)

    group = parent.create_group(key)
    group.attrs["encoding"] = "matrix"
    _write_numbers(group, "values", values, compression)
    _write_labels(group, "rows", frame.index)
    _write_labels(group, "columns", frame.columns)


def _write_vector(parent: h5py.Group, key: str, series: pd.Series, compression) -> None:
    if not isinstance(series, pd.Series) or not pd.api.types.is_numeric_dtype(series.dtype):
        raise TypeError(f"{key} must be a numeric Series")
    group = parent.create_group(key)
    group.attrs["encoding"] = "vector"
    _write_numbers(group, "values", series.to_numpy(dtype=np.float64, na_value=np.nan), compression)
    _write_labels(group, "index", series.index)


def _write_label_lists(parent: h5py.Group, key: str, mapping: dict, compression=None) -> None:
    group = parent.create_group(key)
    group.attrs["encoding"] = "label-lists"
    lists = [list(labels) for labels in mapping.values()]
    _write_labels(group, "names", list(mapping))
    group.create_dataset("counts", data=np.array([len(labels) for labels in lists], dtype=np.int64))
    _write_labels(group, "items", [label for labels in lists for label in labels])


def _write_labels(parent: h5py.Group, key: str, labels, compression=None) -> None:
    labels = list(labels.to_numpy() if isinstance(labels, pd.Series) else labels)
    if labels and all(isinstance(x, int | np.integer) and not isinstance(x, bool | np.bool_) for x in labels):
        dataset = parent.create_dataset(key, data=np.array(labels, dtype=np.int64))
    else:
        dataset = parent.create_dataset(key, data=np.array([str(x) for x in labels], dtype=object), dtype=_STRING)
    dataset.attrs["encoding"] = "labels"


def _write_numbers(parent: h5py.Group, key: str, values: np.ndarray, compression) -> None:
    options = {"compression": compression, "shuffle": True} if compression and values.size else {}
    parent.create_dataset(key, data=values, **options)


def _to_json(value):
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


_WRITERS = {
    "matrix": _write_matrix,
    "vector": _write_vector,
    "labels": _write_labels,
    "label-series": _write_labels,
    "label-lists": _write_label_lists,
}


# Reading


def _read_matrix(group: h5py.Group) -> pd.DataFrame:
    return pd.DataFrame(group["values"][()], index=_read_index(group["rows"]), columns=_read_index(group["columns"]))


def _read_vector(group: h5py.Group) -> pd.Series:
    return pd.Series(group["values"][()], index=_read_index(group["index"]))


def _read_label_lists(group: h5py.Group) -> dict[str, list]:
    names = _read_labels(group["names"])
    items = _read_labels(group["items"])
    ends = np.cumsum(group["counts"][()])
    starts = ends - group["counts"][()]
    return {name: items[start:end] for name, start, end in zip(names, starts, ends, strict=True)}


def _read_labels(dataset: h5py.Dataset) -> list:
    if dataset.dtype.kind == "i":
        return [int(x) for x in dataset[()]]
    return list(dataset.asstr()[()])


def _read_index(dataset: h5py.Dataset) -> pd.Index:
    return pd.Index(_read_labels(dataset))


def _read_series_of_labels(dataset: h5py.Dataset) -> pd.Series:
    return pd.Series(_read_labels(dataset))


_READERS = {
    "matrix": _read_matrix,
    "vector": _read_vector,
    "labels": _read_labels,
    "label-series": _read_series_of_labels,
    "label-lists": _read_label_lists,
}


def _text(value) -> str | None:
    if isinstance(value, bytes | np.bytes_):
        return value.decode("utf-8")
    return None if value is None else str(value)
