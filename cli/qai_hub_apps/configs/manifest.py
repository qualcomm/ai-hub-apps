# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from pydantic import Field, ValidationError
from typing_extensions import Self

from qai_hub_apps import __version__, _is_dev
from qai_hub_apps.configs.base_config import BaseConfig
from qai_hub_apps.configs.model_asset import ModelAsset
from qai_hub_apps.errors import QAIHubAppsError

logger = logging.getLogger(__name__)

# Provenance file written into every fetched app dir.
MANIFEST_FILENAME = "qai_hub_apps.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ModelProvenance(BaseConfig):
    """Records a model placed in an app and the files it put there.

    For apps with ``supported_models``, there is one entry per app component:
    ``component`` is the app component and ``component_key`` the model
    component that fills it. For example, ``mediapipe_hand_gesture_ubuntu_py`` app
    uses the ``canned_gesture_classifier`` component of ``mediapipe_hand_gesture``
    (``model_id``) model as its ``gesture_classifier`` component.

    NOTE: ``files`` exists because the asset's ``metadata.json`` does not list
    every file packaged in the download (e.g. weight sidecars), so it cannot be
    used to clean up a previous model. Once metadata.json is complete this can
    be dropped in favour of deriving the file list from it:
    https://github.com/qcom-ai-hub/tetracode/issues/19248
    """

    model_id: str
    component: str | None = None
    component_key: str | None = None
    requested: ModelAsset | None = None
    files: list[str] = Field(default_factory=list)
    fetched_at: str = Field(default_factory=_now)


class Manifest(BaseConfig):
    """Provenance for a fetched app: the versions that fetched it and its model."""

    cli_version: str | None = None
    qai_hub_models_version: str | None = None
    registry_version: str | None = None
    fetched_at: str | None = None
    models: list[ModelProvenance] = Field(default_factory=list)

    @classmethod
    def load(cls, app_dir: Path, app_id: str | None = None) -> Self:
        """Read the manifest from *app_dir*, or an empty one if it is absent or unreadable.

        Parameters
        ----------
        app_dir
            The fetched app directory.
        app_id
            The app's ID, for the re-fetch hint in the warning.

        Returns
        -------
        Self
            The manifest.

        Raises
        ------
        QAIHubAppsError
            If the manifest was written by a different qai-hub-apps version, as
            its format may differ. Dev builds log a warning and load it instead.
        """
        path = app_dir / MANIFEST_FILENAME
        try:
            text = path.read_text()
        except OSError:
            logger.debug("No manifest at %s", path)
            return cls()
        try:
            manifest = cls.model_validate_json(text)
        except ValidationError:
            logger.debug("Unreadable manifest at %s", path)
            return cls()
        if manifest.cli_version != __version__:
            message = (
                f"'{app_dir.as_posix()}' was fetched by qai-hub-apps "
                f"{manifest.cli_version or 'an older version'}, but this is "
                f"{__version__}; its recorded models may not be read correctly. "
                "Re-fetch the app with this version:\n"
                f"  qai-hub-apps fetch {app_id or '<app_id>'} --overwrite"
            )
            if not _is_dev():
                raise QAIHubAppsError(message)
            logger.warning(message)
        return manifest

    def write(self, app_dir: Path) -> None:
        """Write this manifest into *app_dir*, recording this CLI's version."""
        self.cli_version = __version__
        data = self.model_dump(mode="json", exclude_none=True)
        path = app_dir / MANIFEST_FILENAME
        path.write_text(
            json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8"
        )
        logger.debug("Wrote manifest %s: %s", MANIFEST_FILENAME, data)
