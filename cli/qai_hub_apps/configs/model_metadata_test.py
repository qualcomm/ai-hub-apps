# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

import json

import pytest

from qai_hub_apps.configs.model_metadata import (
    ModelMetadataError,
    load_model_metadata,
    write_model_metadata,
)
from qai_hub_apps.conftest import make_model_asset


def test_load_proto_metadata(tmp_path):
    asset = make_model_asset(
        tmp_path,
        model_files=["detector/detector.onnx", "classifier.onnx"],
        supplementary_files=["detector/detector.data", "labels.txt"],
    )
    metadata = load_model_metadata(asset / "metadata.json")
    assert metadata.model_id == "test_model"
    assert [f.filename for f in metadata.model_files] == [
        "detector/detector.onnx",
        "classifier.onnx",
    ]
    assert [f.filename for f in metadata.supplementary_files] == [
        "detector/detector.data",
        "labels.txt",
    ]


def test_load_invalid_json_raises(tmp_path):
    path = tmp_path / "metadata.json"
    path.write_text("{")
    with pytest.raises(ModelMetadataError, match="Could not parse"):
        load_model_metadata(path)


def test_load_non_object_raises(tmp_path):
    path = tmp_path / "metadata.json"
    path.write_text("[]")
    with pytest.raises(ModelMetadataError, match="no model metadata"):
        load_model_metadata(path)


def test_write_round_trips(tmp_path):
    asset = make_model_asset(tmp_path / "asset", model_files=["test_model.tflite"])
    metadata = load_model_metadata(asset / "metadata.json")
    out = tmp_path / "metadata.json"
    write_model_metadata(metadata, out)
    assert load_model_metadata(out) == metadata


def test_load_invalid_proto_metadata_file_raises(tmp_path):
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps({"model_id": "x", "model_files": [{"bogus": 1}]}))
    with pytest.raises(ModelMetadataError, match="Could not parse"):
        load_model_metadata(path)
