# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

import json

import pytest

from qai_hub_apps.configs.manifest import MANIFEST_FILENAME, Manifest
from qai_hub_apps.errors import QAIHubAppsError


def _write_old_manifest(app_dir):
    (app_dir / MANIFEST_FILENAME).write_text(
        json.dumps({"cli_version": "0.0.1", "models": [{"model_id": "m"}]})
    )


def test_load_manifest_from_another_version_raises(tmp_path, monkeypatch):
    monkeypatch.setattr("qai_hub_apps.configs.manifest._is_dev", lambda: False)
    _write_old_manifest(tmp_path)
    with pytest.raises(QAIHubAppsError, match="fetch my_app --overwrite"):
        Manifest.load(tmp_path, "my_app")


def test_load_manifest_from_another_version_warns_on_dev(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr("qai_hub_apps.configs.manifest._is_dev", lambda: True)
    _write_old_manifest(tmp_path)
    assert Manifest.load(tmp_path, "my_app").models[0].model_id == "m"
    assert "fetched by qai-hub-apps 0.0.1" in caplog.text
    assert "qai-hub-apps fetch my_app --overwrite" in caplog.text
