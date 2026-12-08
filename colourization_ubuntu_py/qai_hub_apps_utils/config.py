# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""An app's own configuration: its ``info.yaml`` and its models' ``metadata.json``."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class AppInfo:
    """An app's ``info.yaml``.

    Attributes
    ----------
    name
        Display name, e.g. ``"Posenet Pose Estimation"``.
    use_case
        Task the app performs, e.g. ``"Pose Estimation"``.
    precisions
        Precisions the app ships, e.g. ``["w8a8"]``.
    runtime
        Inference runtime, e.g. ``"tflite"``.
    model_components
        App component name to model path relative to the app, from
        ``supported_models.components`` ``dst_path``. Empty paths for apps that fetch their
        models at runtime.
    supported_models
        App component name to the ``model_id[:component_key]`` entries that can
        fill it, from ``supported_models.components`` ``aihm_model_ids``.
    """

    name: str = ""
    use_case: str = ""
    precisions: list[str] = field(default_factory=list)
    runtime: str = ""
    model_components: dict[str, str] = field(default_factory=dict)
    supported_models: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def load(cls, app_root: Path | None = None) -> AppInfo:
        """Read ``info.yaml`` from `app_root`.

        Parameters
        ----------
        app_root
            The app's directory. Defaults to ``$QAIHA_APP_ROOT``, which the entry
            scripts export, else the current directory.

        Returns
        -------
        AppInfo
            The parsed info, or one with empty fields if the file is missing or invalid.
        """
        if app_root is None:
            app_root = Path(os.environ.get("QAIHA_APP_ROOT") or ".")
        try:
            parsed = yaml.safe_load(
                (app_root / "info.yaml").read_text(encoding="utf-8")
            )
        except (OSError, yaml.YAMLError):
            parsed = None
        if not isinstance(parsed, dict):
            return cls()
        supported = parsed.get("supported_models")
        supported = supported if isinstance(supported, dict) else {}
        entries = supported.get("components")
        components = [
            c
            for c in (entries if isinstance(entries, list) else [])
            if isinstance(c, dict)
        ]
        return cls(
            name=str(parsed.get("name") or ""),
            use_case=str(parsed.get("use_case") or ""),
            precisions=[str(p) for p in parsed.get("precisions") or []],
            runtime=str(parsed.get("runtime") or ""),
            model_components={
                str(c.get("name")): str(c.get("dst_path") or "") for c in components
            },
            supported_models={
                str(c.get("name")): [str(m) for m in c.get("aihm_model_ids") or []]
                for c in components
            },
        )


METADATA_FILENAME = "metadata.json"


@dataclass(frozen=True)
class TensorSpec:
    """One model input or output.

    Attributes
    ----------
    name
        Tensor name.
    shape
        Tensor shape.
    """

    name: str
    shape: list[int]


@dataclass(frozen=True)
class ModelFile:
    """One model file and its inputs and outputs.

    Attributes
    ----------
    filename
        Model file name within the models directory.
    inputs
        Input tensors, in the order the model declares them.
    outputs
        Output tensors, in the order the model declares them.
    """

    filename: str
    inputs: list[TensorSpec] = field(default_factory=list)
    outputs: list[TensorSpec] = field(default_factory=list)


def _tensors(specs: Any) -> list[TensorSpec]:
    if isinstance(specs, dict):  # older metadata: tensors keyed by name
        specs = [{"name": name, **spec} for name, spec in specs.items()]
    return [
        TensorSpec(
            name=str(spec.get("name", "")),
            shape=[int(d) for d in spec.get("shape", [])],
        )
        for spec in specs or []
    ]


# Legacy fallback: some apps pin an older AI Hub Models release (via qaihm_version)
# whose metadata.json keys files and tensors by name instead of listing them.
def _model_files(files: Any) -> list[ModelFile]:
    if isinstance(files, dict):  # older metadata: files keyed by name
        files = [{"filename": name, **spec} for name, spec in files.items()]
    return [
        ModelFile(
            filename=str(f["filename"]),
            inputs=_tensors(f.get("inputs")),
            outputs=_tensors(f.get("outputs")),
        )
        for f in files
    ]


def _supplementary_files(files: Any) -> list[str]:
    if isinstance(files, dict):  # older metadata: files keyed by name
        return [str(name) for name in files]
    return [str(f["filename"]) for f in files or []]


@dataclass(frozen=True)
class ModelMetadata:
    """A model asset's ``metadata.json``.

    :meth:`load` reads both the proto JSON format and the older format with
    files and tensors keyed by name; everything else works on this dataclass.

    Attributes
    ----------
    model_id
        AI Hub model id, e.g. ``ddcolor``.
    model_files
        The model files, in the order the metadata declares them.
    supplementary_files
        Names of the files shipped next to the model (e.g. ``labels.txt``),
        relative to the models directory.
    """

    model_id: str
    model_files: list[ModelFile]
    supplementary_files: list[str] = field(default_factory=list)

    @property
    def model_file(self) -> ModelFile:
        """The first model file."""
        return self.model_files[0]

    @property
    def model_filename(self) -> str:
        """Name of the first model file within the models directory."""
        return self.model_file.filename

    @property
    def input(self) -> TensorSpec:
        """The first input of the first model file."""
        return self.model_file.inputs[0]

    @classmethod
    def load(cls, models_dir: Path, component: str | None = None) -> ModelMetadata:
        """Read the metadata placed in *models_dir*.

        Parameters
        ----------
        models_dir
            Directory containing the model files and their metadata.
        component
            App component (a ``supported_models.components`` ``name`` in
            ``info.yaml``) to read ``<component>_metadata.json`` for, as
            ``qai-hub-apps fetch`` places it for apps with several components.
            Falls back to ``metadata.json``, which describes every model file of
            an asset copied in by hand. Leave unset for single-component apps.

        Returns
        -------
        ModelMetadata
            The parsed metadata.

        Raises
        ------
        FileNotFoundError
            If no metadata file is present in *models_dir*.
        ValueError
            If the metadata declares no model files.
        """
        path = models_dir / METADATA_FILENAME
        if component is not None:
            component_path = models_dir / f"{component}_{METADATA_FILENAME}"
            if component_path.exists() or not path.exists():
                path = component_path
        if not path.exists():
            raise FileNotFoundError(
                f"{path.name} not found at {path}. It ships alongside the model in "
                "the AI Hub asset bundle; fetch the app with `qai-hub-apps fetch` "
                "or place it in the models directory next to the model file."
            )
        parsed = json.loads(path.read_text(encoding="utf-8"))
        model_files = _model_files(parsed.get("model_files") or [])
        if not model_files:
            raise ValueError(f"{path} declares no model files.")
        model_id = parsed.get("model_id") or Path(model_files[0].filename).stem
        return cls(
            model_id=str(model_id),
            model_files=model_files,
            supplementary_files=_supplementary_files(parsed.get("supplementary_files")),
        )
