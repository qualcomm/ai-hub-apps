# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

import itertools
from collections.abc import Iterator
from enum import Enum, unique
from pathlib import PurePosixPath

from pydantic import (
    ConfigDict,
    Field,
    field_validator,
    model_serializer,
    model_validator,
)

from qai_hub_apps.configs.base_config import BaseConfig
from qai_hub_apps.configs.field_types import Device, Precision, TargetRuntime

# Per-app metadata file.
INFO_FILENAME = "info.yaml"


@unique
class AppStatus(Enum):
    UNPUBLISHED = "unpublished"  # WIP: not on the website or CLI, but tested in CI
    PUBLISHED = "published"  # Live on the website, in the CLI, and tested
    PUBLISHED_WEBSITE_ONLY = (
        "published_website_only"  # On the website only; not CLI-fetchable or tested
    )
    DEPRECATED = "deprecated"  # Like published, but carries a deprecation notice


@unique
class AppLanguage(Enum):
    PYTHON = "Python"
    CPP = "C++"
    JAVA = "Java"
    KOTLIN = "Kotlin"
    GO = "Go"


@unique
class AppType(Enum):
    ANDROID = "android"
    WINDOWS = "windows"
    UBUNTU = "ubuntu"
    IMSDK = "imsdk"


class AppUrl(BaseConfig):
    source: str


class ComponentRef(BaseConfig):
    """One ``supported_models`` ``aihm_model_ids`` entry: a model component an app accepts.

    Written in ``info.yaml`` as ``model_id[:component_key]``:

    - ``yolox``: the only component of model ``yolox``.
    - ``mediapipe_hand_gesture:palm_detector``: component ``palm_detector`` of
      that model (the stem of its file in the asset's ``metadata.json``).
    """

    model_config = ConfigDict(frozen=True)

    model_id: str
    component_key: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _parse(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        model_id, sep, key = value.partition(":")
        if not model_id or (sep and not key) or ":" in key:
            raise ValueError(
                f"Invalid model reference '{value}'; expected 'model_id' or "
                "'model_id:component_key'."
            )
        return {"model_id": model_id, "component_key": key or None}

    @model_serializer
    def _serialize(self) -> str:
        return str(self)

    def __str__(self) -> str:
        if self.component_key is None:
            return self.model_id
        return f"{self.model_id}:{self.component_key}"


class SupportedModel(BaseConfig):
    """One app component: where its model file goes and what can fill it.

    Attributes
    ----------
    name
        App component name.
    dst_path
        Destination path of the component's model file, relative to the app
        root. Left out (empty) for apps that fetch their models at runtime.
    aihm_model_ids
        The model components that can fill it, in order of preference.
    """

    name: str
    dst_path: str = ""
    aihm_model_ids: list[ComponentRef]


class SupplementaryFile(BaseConfig):
    """Where to place one of a model asset's supplementary files.

    Attributes
    ----------
    name
        File name, as the asset's ``metadata.json`` lists it (e.g. ``labels.txt``).
    dst_path
        Destination path, relative to the app root.
    """

    name: str
    dst_path: str


class SupportedModels(BaseConfig):
    """The model components an app needs, where each goes, and what can fill it.

    The examples on the methods below use this ``info.yaml`` snippet: a
    detector and a classifier, each with two models to choose from::

        supported_models:
          supplementary_files:
            - name: labels.txt
              dst_path: assets/labels.txt
          components:
            - name: detector
              dst_path: models/detector.tflite
              aihm_model_ids: [yolo:det, ssd:det]
            - name: classifier
              dst_path: models/classifier.tflite
              aihm_model_ids: [resnet:cls, vit:cls]

    Attributes
    ----------
    components
        The app's components, in order.
    supplementary_files
        Destinations for supplementary files. Whichever component's model brings
        a listed file, it is placed there; any other supplementary file goes
        next to its model file.
    """

    components: list[SupportedModel]
    supplementary_files: list[SupplementaryFile] = Field(default_factory=list)

    @property
    def supplementary_paths(self) -> dict[str, str]:
        """Supplementary file name to its destination path."""
        return {f.name: f.dst_path for f in self.supplementary_files}

    @property
    def paths(self) -> dict[str, str]:
        """App component name to the destination path of its model file."""
        return {c.name: c.dst_path for c in self.components}

    @property
    def models(self) -> dict[str, list[ComponentRef]]:
        """App component name to the model components that can fill it."""
        return {c.name: c.aihm_model_ids for c in self.components}

    @model_validator(mode="after")
    def _validate(self) -> SupportedModels:
        """Check the YAML is consistent.

        - At least one component, with unique names, each with at least one
          entry and no duplicates.
        - No two components share a destination path.
        - ``supplementary_files`` names are unique bare file names, and their
          destinations are distinct and differ from every component's.
        """
        if not self.components:
            raise ValueError("supported_models.components must not be empty.")
        names = [c.name for c in self.components]
        if len(set(names)) != len(names):
            raise ValueError("supported_models.components names must be unique.")
        for c in self.components:
            if not c.aihm_model_ids:
                raise ValueError(
                    f"supported_models component {c.name}: aihm_model_ids must "
                    "not be empty."
                )
            if len({str(r) for r in c.aihm_model_ids}) != len(c.aihm_model_ids):
                raise ValueError(
                    f"supported_models component {c.name}: aihm_model_ids has "
                    "duplicate entries."
                )
        paths = [c.dst_path for c in self.components if c.dst_path]
        if len(set(paths)) != len(paths):
            raise ValueError("supported_models.components paths must be unique.")
        for f in self.supplementary_files:
            if not f.name or PurePosixPath(f.name).name != f.name:
                raise ValueError(
                    f"supported_models.supplementary_files name '{f.name}' must be "
                    "a file name, as the asset's metadata.json lists it."
                )
            if not f.dst_path:
                raise ValueError(
                    f"supported_models.supplementary_files {f.name} needs a "
                    "destination path."
                )
        if len(self.supplementary_paths) != len(self.supplementary_files):
            raise ValueError(
                "supported_models.supplementary_files names must be unique."
            )
        dsts = list(self.supplementary_paths.values())
        if len(set(dsts)) != len(dsts) or set(dsts) & set(paths):
            raise ValueError(
                "supported_models.supplementary_files destinations must be unique "
                "and differ from every components dst_path."
            )
        return self

    @property
    def has_paths(self) -> bool:
        """Whether every component has a destination path.

        True for the example above; False for an app that fetches its models
        at runtime (no ``dst_path``).
        """
        return all(self.paths.values())

    @property
    def has_no_paths(self) -> bool:
        """Whether no component has a destination path.

        False for the example above; True when no entry sets ``dst_path``.
        """
        return not any(self.paths.values())

    def combinations(self) -> Iterator[dict[str, ComponentRef]]:
        """Every choice of one entry per component, in listed order.

        Every entry works with every entry of another component, so the
        example above yields all four pairs::

            {"detector": yolo:det, "classifier": resnet:cls}
            {"detector": yolo:det, "classifier": vit:cls}
            {"detector": ssd:det, "classifier": resnet:cls}
            {"detector": ssd:det, "classifier": vit:cls}

        Yields
        ------
        dict[str, ComponentRef]
            App component to the entry chosen for it.
        """
        names = list(self.models)
        for choice in itertools.product(*(self.models[n] for n in names)):
            yield dict(zip(names, choice, strict=True))

    def first_combination(
        self, fixed: dict[str, ComponentRef] | None = None
    ) -> dict[str, ComponentRef] | None:
        """The first combination that uses every entry in *fixed*.

        With the example above, ``first_combination()`` is ``{detector: yolo:det,
        classifier: resnet:cls}``, and ``first_combination({"classifier":
        vit:cls})`` is ``{detector: yolo:det, classifier: vit:cls}``.

        Parameters
        ----------
        fixed
            App component to the entry it must use.

        Returns
        -------
        dict[str, ComponentRef] | None
            One entry per component, or None if no combination uses *fixed*.
        """
        fixed = fixed or {}
        return next(
            (
                combo
                for combo in self.combinations()
                if all(combo[c] == ref for c, ref in fixed.items())
            ),
            None,
        )

    def default_model_arg(self) -> str:
        """``component:model,...`` for the first combination.

        This is the ``--model`` value used when none is given (``run``,
        ``--model-selection first``). For the example above it is
        ``"detector:yolo:det,classifier:resnet:cls"``.

        Returns
        -------
        str
            The ``--model`` value.
        """
        combo = self.first_combination()
        assert combo is not None  # validation guarantees every component has an entry
        return ",".join(f"{c}:{ref}" for c, ref in combo.items())

    @property
    def model_ids(self) -> list[str]:
        """Every model ID referenced by ``aihm_model_ids``, in first-seen order.

        ``["yolo", "ssd", "resnet", "vit"]`` for the example above; a model
        listed under several components appears once.
        """
        return list(
            dict.fromkeys(ref.model_id for refs in self.models.values() for ref in refs)
        )


class AppInfo(BaseConfig):
    """CLI-facing app info — the fields written to registry.yaml."""

    name: str
    id: str
    status: AppStatus
    headline: str
    description: str
    domain: str
    use_case: str
    app_repo_url: str
    app_type: AppType
    runtime: list[TargetRuntime]
    precisions: list[Precision]
    # Model components the app needs, where each goes, and the models that fill it
    supported_models: SupportedModels
    languages: list[AppLanguage] = []
    supported_devices: list[Device] = Field(default_factory=list)
    disable_cli_model_fetch: bool = False  # Apps that fetch their model at runtime
    url: AppUrl | None = None
    # Shown by the CLI for DEPRECATED apps; a default is used when unset.
    deprecation_notice: str | None = None
    # Supported AI Hub Models version, used to download model assets.
    # If None, uses installed version as supported.
    qaihm_version: str | None = None

    @property
    def model_ids(self) -> list[str]:
        """Every model ID the app supports, in first-seen order."""
        return self.supported_models.model_ids

    @field_validator("runtime", mode="before")
    @classmethod
    def _normalize_runtime(cls, value: object) -> object:
        """Normalize runtime; a single value is wrapped into a list."""
        if isinstance(value, str):
            return [value]
        return value

    @model_validator(mode="after")
    def _validate_model_paths(self) -> AppInfo:
        if self.disable_cli_model_fetch:
            if not self.supported_models.has_no_paths:
                raise ValueError(
                    "Apps with disable_cli_model_fetch=True fetch their models at "
                    "runtime; leave out every supported_models.components dst_path."
                )
        elif (
            self.status != AppStatus.PUBLISHED_WEBSITE_ONLY
            and not self.supported_models.has_paths
        ):
            raise ValueError(
                "Every supported_models.components entry needs a destination path, "
                "unless disable_cli_model_fetch is set or the app is "
                "published_website_only."
            )
        return self
