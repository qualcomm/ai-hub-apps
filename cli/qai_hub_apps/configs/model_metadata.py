# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""Read, query and write a model asset's ``metadata.json``."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from google.protobuf import json_format
from qai_hub_models_cli.errors import CLIUserError
from qai_hub_models_cli.proto.model_metadata_pb2 import (
    ModelFileMetadata,
    ModelMetadata,
)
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


def component_key(filename: str) -> str:
    """Return the component key of a model file: its name without the extension.

    Parameters
    ----------
    filename
        A ``model_files[].filename``, relative to the asset root.

    Returns
    -------
    str
        The component key.
    """
    return PurePosixPath(filename).stem


def model_components(metadata: ModelMetadata) -> dict[str, ModelFileMetadata]:
    """Map each component key in *metadata* to its model file.

    Parameters
    ----------
    metadata
        The asset metadata.

    Returns
    -------
    dict[str, ModelFileMetadata]
        Component key to model file, in declaration order.

    Raises
    ------
    ModelMetadataError
        If two model files share a component key.
    """
    components: dict[str, ModelFileMetadata] = {}
    for model_file in metadata.model_files:
        key = component_key(model_file.filename)
        if key in components:
            raise ModelMetadataError(
                f"Model '{metadata.model_id}' has more than one file for component "
                f"'{key}': {components[key].filename}, {model_file.filename}"
            )
        components[key] = model_file
    return components


def supplementary_files_for(metadata: ModelMetadata, key: str) -> list[str]:
    """Return the supplementary files that belong to component *key*.

    A supplementary file belongs to every component whose model file is in the
    same directory of the asset; one at the asset root belongs to every component.

    Parameters
    ----------
    metadata
        The asset metadata.
    key
        A component key of *metadata*.

    Returns
    -------
    list[str]
        Supplementary filenames, relative to the asset root.
    """
    folders = {PurePosixPath(model_components(metadata)[key].filename).parent}
    folders.add(PurePosixPath("."))
    return [
        f.filename
        for f in metadata.supplementary_files
        if PurePosixPath(f.filename).parent in folders
    ]


def unlisted_files(metadata: ModelMetadata, asset_dir: Path) -> list[str]:
    """Return the files in *asset_dir* that *metadata* does not list.

    Parameters
    ----------
    metadata
        The asset metadata.
    asset_dir
        The extracted asset.

    Returns
    -------
    list[str]
        Paths relative to *asset_dir*, sorted.
    """
    listed = {METADATA_FILENAME}
    listed.update(f.filename for f in metadata.model_files)
    listed.update(f.filename for f in metadata.supplementary_files)
    return sorted(
        name
        for path in asset_dir.rglob("*")
        if path.is_file()
        and (name := path.relative_to(asset_dir).as_posix()) not in listed
    )
