# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import ConfigDict, model_validator

from qai_hub_apps.configs.base_config import BaseConfig
from qai_hub_apps.utils.devices import device_to_chipset


class ModelAsset(BaseConfig):
    """Identifies a model to bundle into an app.

    Either ``model_id`` (downloaded from AI Hub) or ``path`` (a locally-exported
    model directory or ``.zip``) is set. For a local export, ``model_id`` is
    derived from the export's ``metadata.json`` and ``chipset``/``device`` do
    not apply.

    ``chipset`` and ``device`` are mutually exclusive ways to target an asset.
    """

    # Hashable, so it can key a dict that dedupes asset downloads.
    model_config = ConfigDict(frozen=True)

    model_id: str | None = None
    chipset: str | None = None
    device: str | None = None
    path: Path | None = None

    @model_validator(mode="after")
    def _check_exclusive_target(self) -> ModelAsset:
        if self.chipset is not None and self.device is not None:
            raise ValueError("Provide at most one of 'chipset' or 'device'.")
        return self

    def resolved_chipset(self) -> str | None:
        """The chipset this targets, whichever way the target was named.

        Returns
        -------
        str | None
            The chipset, or None when no target was given.

        Raises
        ------
        KeyError
            If ``device`` is not a known AI Hub device.
        """
        if self.chipset is not None:
            return self.chipset
        if self.device is not None:
            return device_to_chipset(self.device)
        return None

    def __str__(self) -> str:
        if self.path is not None:
            return f"the model at '{self.path}'"
        target = self.chipset or self.device
        if target is None:
            return f"'{self.model_id}'"
        return f"'{self.model_id}' for '{target}'"


@dataclass(frozen=True)
class ModelRequest:
    """The model(s) a user asked to bundle into an app, before resolution.

    ``model_arg`` is the raw ``--model`` value: a single entry, applied to every
    app component, or a comma-separated list of ``component:entry`` pairs. An
    entry is a model ID (``model_id[:component_key]``) or a path to a local
    export. ``kind`` says how entries are read: ``"id"``, ``"path"``, or
    ``"auto"`` (a path if it exists, otherwise a model ID).

    ``chipset`` and ``device`` target every downloaded model.
    """

    model_arg: str
    kind: Literal["auto", "id", "path"] = "auto"
    chipset: str | None = None
    device: str | None = None

    def __post_init__(self) -> None:
        if self.chipset is not None and self.device is not None:
            raise ValueError("Provide at most one of 'chipset' or 'device'.")

    def __str__(self) -> str:
        target = self.chipset or self.device
        if target is None:
            return f"'{self.model_arg}'"
        return f"'{self.model_arg}' for '{target}'"


@dataclass(frozen=True)
class ComponentSelection:
    """The asset chosen for one app component.

    ``component_key`` names the asset component to use; None means the asset's
    only component.
    """

    component: str
    asset: ModelAsset
    component_key: str | None = None
