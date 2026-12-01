# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from google.protobuf import json_format
from qai_hub_models_cli.proto.model_metadata_pb2 import ModelMetadata
from qai_hub_models_cli.proto.platform_pb2 import (
    DeviceInfo,
    OperatingSystem,
    OperatingSystemType,
)

from qai_hub_apps.configs.app_yaml import (
    INFO_FILENAME,
    AppInfo,
    AppLanguage,
    AppType,
)
from qai_hub_apps.configs.model_metadata import (
    METADATA_FILENAME,
    write_model_metadata,
)
from qai_hub_apps.registry.base import App, Registry
from qai_hub_apps.utils import scripts

TEST_DEVICE = "Snapdragon X Elite CRD"
TEST_DEVICE_2 = "Dragonwing IQ-9075 EVK"
TEST_ANDROID_DEVICE = "Samsung Galaxy S25"


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "integration: end-to-end tests that exercise the full CLI stack (run with -m integration)",
    )


def single_model(*model_ids: str, path: str = "models/model.onnx") -> dict:
    """``supported_models`` for one component ``model`` at *path*."""
    return {
        "components": [
            {"name": "model", "dst_path": path, "aihm_model_ids": list(model_ids)}
        ]
    }


def app_info_defaults(**overrides: object) -> dict:
    """The AppInfo field defaults shared by the CLI and internal factories.

    ``models=[...]`` is shorthand for a single-component ``supported_models``.
    """
    defaults: dict = dict(
        name="Test App",
        id="test_app",
        status="published",
        headline="Test headline",
        description="Test description",
        domain="Test",
        use_case="Testing",
        app_repo_url="https://github.com/test/app",
        app_type=AppType.UBUNTU,
        runtime="onnx",
        supported_models=single_model("test_model"),
        precisions=["float"],
        languages=[AppLanguage.PYTHON],
        url=None,
    )
    models = overrides.pop("models", None)
    if models is not None:
        defaults["supported_models"] = single_model(*models)  # type: ignore[misc]
    if overrides.get("disable_cli_model_fetch"):
        sm = overrides.get("supported_models", defaults["supported_models"])
        overrides["supported_models"] = {
            **sm,  # type: ignore[dict-item]
            "components": [
                {k: v for k, v in c.items() if k != "dst_path"}
                for c in sm["components"]  # type: ignore[index]
            ],
        }
    defaults.update(overrides)
    return defaults


def make_app_info(**overrides) -> AppInfo:
    """Factory for AppInfo with sensible defaults. Accepts keyword overrides."""
    return AppInfo(**app_info_defaults(**overrides))


def make_model_asset(
    path: Path,
    *,
    model_files: Sequence[str],
    model_id: str | None = "test_model",
    supplementary_files: Sequence[str] = (),
    extra_files: Sequence[str] = (),
    with_metadata: bool = True,
) -> Path:
    """Create an extracted model asset in *path* and return it.

    Writes each model, supplementary and extra file (paths may be nested) plus a
    ``metadata.json`` listing the model and supplementary files. ``extra_files``
    are left out of the metadata; ``model_id=None`` leaves that field out.
    """
    path.mkdir(parents=True, exist_ok=True)
    for name in (*model_files, *supplementary_files, *extra_files):
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(f"{model_id}:{name}")
    if not with_metadata:
        return path
    metadata_path = path / METADATA_FILENAME
    metadata = json_format.ParseDict(
        {
            "model_id": model_id or "",
            "model_files": [{"filename": name} for name in model_files],
            "supplementary_files": [{"filename": n} for n in supplementary_files],
        },
        ModelMetadata(),
    )
    write_model_metadata(metadata, metadata_path)
    return path


def make_device(
    name: str = TEST_ANDROID_DEVICE,
    ostype: int = OperatingSystemType.OPERATING_SYSTEM_TYPE_ANDROID,
    os_version: str = "15",
    chipset: str = "qualcomm-snapdragon-8-elite-for-galaxy",
) -> DeviceInfo:
    """Factory for a DeviceInfo proto with sensible defaults."""
    return DeviceInfo(
        name=name,
        chipset=chipset,
        os=OperatingSystem(ostype=ostype, version=os_version),
    )


@pytest.fixture(autouse=True)
def reset_registry_singleton():
    """Clear the Registry singleton between tests to prevent cross-test contamination."""
    Registry._instance = None
    yield
    Registry._instance = None


@pytest.fixture(autouse=True)
def reset_non_interactive(monkeypatch):
    """Keep --yes from leaving prompts auto-approved for the rest of the session."""
    monkeypatch.setattr(scripts, "NON_INTERACTIVE", False)


@pytest.fixture(autouse=True)
def configure_test_logging():
    """Run the package logger at debug level so caplog sees every record."""
    logger = logging.getLogger("qai_hub_apps")
    saved_level = logger.level
    logger.setLevel(logging.DEBUG)
    yield
    logger.setLevel(saved_level)


@pytest.fixture
def sample_app_dir(tmp_path) -> Callable[[App], Path]:
    """Factory: create a fetched-app dir (info.yaml + build.sh + build.ps1) for an App."""

    def _make(app: App) -> Path:
        app_dir = tmp_path / app.id
        app_dir.mkdir(parents=True, exist_ok=True)
        (app_dir / INFO_FILENAME).write_text(f"id: {app.id}\n", encoding="utf-8")
        (app_dir / "build.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
        (app_dir / "build.ps1").write_text("", encoding="utf-8")
        return app_dir

    return _make


@pytest.fixture
def sample_registry_yaml(tmp_path: Path) -> Path:
    """Write a minimal valid registry.yaml to a temp file and return its path."""
    from qai_hub_apps import __version__

    content = f"""\
schema_version: '1.1'
min_cli_version: 0.0.1
version: '{__version__}'
apps:
- name: Test App
  id: test_app
  status: published
  headline: Test headline
  description: Test description
  domain: Test
  use_case: Testing
  app_repo_url: https://github.com/test/app
  app_type: ubuntu
  runtime: onnx
  supported_models:
    components:
      - name: model
        dst_path: models/model.onnx
        aihm_model_ids: [test_model]
  precisions: [float]
  languages: [Python]
"""
    p = tmp_path / "registry.yaml"
    p.write_text(content)
    return p
