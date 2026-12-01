# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""Read, query and write a model asset's ``metadata.json``."""

from __future__ import annotations

from pathlib import Path

from google.protobuf import json_format
from qai_hub_models_cli.errors import CLIUserError
from qai_hub_models_cli.proto.model_metadata_pb2 import ModelMetadata
from qai_hub_models_cli.proto_helpers.model_metadata import read_model_metadata

METADATA_FILENAME = "metadata.json"


class ModelMetadataError(ValueError):
    """Raised when a metadata.json cannot be parsed or is inconsistent."""


def load_model_metadata(path: Path) -> ModelMetadata:
    """Load a metadata.json file.

    Parameters
    ----------
    path
        Path to the metadata.json file.

    Returns
    -------
    ModelMetadata
        The parsed metadata.

    Raises
    ------
    ModelMetadataError
        If the file is not valid JSON or not valid model metadata.
    """
    try:
        metadata = read_model_metadata(path)
    except CLIUserError as e:
        raise ModelMetadataError(str(e)) from e
    # read_model_metadata parses a JSON array, like an empty object ('{}'), as empty metadata.
    if metadata == ModelMetadata():
        raise ModelMetadataError(f"{path} contains no model metadata.")
    return metadata


def write_model_metadata(metadata: ModelMetadata, path: Path) -> None:
    """Write *metadata* to *path* in the proto JSON format.

    Parameters
    ----------
    metadata
        The metadata to write.
    path
        Destination file.
    """
    # TODO: replace with qai_hub_models_cli's write_model_metadata once it exists:
    # https://github.com/qcom-ai-hub/tetracode/issues/22543
    text = json_format.MessageToJson(metadata, preserving_proto_field_name=True)
    path.write_text(text + "\n", encoding="utf-8")
