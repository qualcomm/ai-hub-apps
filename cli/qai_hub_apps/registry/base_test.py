# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from qai_hub_models_cli.proto_helpers.release_assets import AssetNotFoundError

from qai_hub_apps.configs.app_yaml import AppLanguage, AppType, AppUrl
from qai_hub_apps.configs.manifest import MANIFEST_FILENAME, Manifest, ModelProvenance
from qai_hub_apps.configs.model_asset import ModelAsset, ModelRequest
from qai_hub_apps.conftest import (
    TEST_DEVICE,
    TEST_DEVICE_2,
    make_app_info,
    make_model_asset,
    single_model,
)
from qai_hub_apps.errors import (
    AppIncompatibleError,
    AppNotFoundError,
    InvalidArgumentError,
    ModelAssetNotFoundError,
    QAIHubAppsError,
)
from qai_hub_apps.registry.base import (
    DEFAULT_DEPRECATION_MESSAGE,
    App,
    Registry,
    _make_app,
)
from qai_hub_apps.registry.filters import AppFilter
from qai_hub_apps.registry.python_app import PythonApp


def _make_export_dir(
    parent: Path,
    *,
    model_files: list[str],
    model_id: str | None = "test_model",
    with_metadata: bool = True,
    as_zip: bool = False,
) -> Path:
    """Create a locally-exported model (metadata.json + model files).

    Returns the export directory, or — when ``as_zip`` is True — a ``.zip`` of it.
    """
    import zipfile

    export = make_model_asset(
        parent / "export",
        model_files=model_files,
        model_id=model_id,
        with_metadata=with_metadata,
    )
    if as_zip:
        zip_path = parent / "export.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            for item in export.iterdir():
                zf.write(item, item.name)
        return zip_path
    return export


def _make_fake_download(
    *,
    model_files: list[str] | None = None,
    supplementary_files: list[str] | None = None,
    extra_files: list[str] | None = None,
    model_id: str | None = "test_model",
    with_metadata: bool = True,
):
    """Build a fake `download` for model assets with customizable contents.

    For model URLs, writes the given model and supplementary files plus a
    metadata.json listing them; `extra_files` are written but left unlisted.
    Set `with_metadata=False` to omit the metadata, or `model_id=None` to leave
    that field out of it.
    """
    model_files = ["model1.onnx"] if model_files is None else model_files
    if supplementary_files is None:
        supplementary_files = ["LICENSE"]

    def fake_download(
        url: str, path: Path, extract: bool = False, quiet: bool = False
    ) -> Path:
        path.mkdir(parents=True, exist_ok=True)
        if "model" in url:
            make_model_asset(
                path,
                model_files=model_files,
                supplementary_files=supplementary_files,
                extra_files=extra_files or (),
                model_id=model_id,
                with_metadata=with_metadata,
            )
        return path

    return fake_download


# Default fake download: one model file + LICENSE, with valid metadata.
fake_download = _make_fake_download()


def test_make_app_returns_python_app_for_python_language():
    info = make_app_info(languages=[AppLanguage.PYTHON])
    app = _make_app(info)
    assert isinstance(app, PythonApp)


def test_make_app_returns_base_app_for_non_python():
    info = make_app_info(languages=[AppLanguage.CPP])
    app = _make_app(info)
    assert type(app) is App


def test_make_app_returns_base_app_for_empty_languages():
    info = make_app_info(languages=[])
    app = _make_app(info)
    assert type(app) is App


def test_registry_version_returns_dev_when_none(tmp_path, monkeypatch):
    monkeypatch.setattr("qai_hub_apps.configs.registry_yaml._is_dev", lambda: True)
    content = """\
schema_version: '1.1'
min_cli_version: 0.0.1
apps: []
"""
    p = tmp_path / "registry.yaml"
    p.write_text(content)
    registry = Registry.load(p)
    assert registry.version == "dev"


def test_registry_version_returns_string_when_set(tmp_path, monkeypatch):
    monkeypatch.setattr("qai_hub_apps.configs.registry_yaml._is_dev", lambda: True)
    content = """\
schema_version: '1.1'
min_cli_version: 0.0.1
version: '1.2.3'
apps: []
"""
    p = tmp_path / "registry.yaml"
    p.write_text(content)
    registry = Registry.load(p)
    assert registry.version == "1.2.3"


def test_find_by_id_exact_match(sample_registry_yaml):
    registry = Registry.load(sample_registry_yaml)
    app = registry.find_by_id("test_app")
    assert app.id == "test_app"


def test_find_by_id_case_insensitive(sample_registry_yaml):
    registry = Registry.load(sample_registry_yaml)
    app = registry.find_by_id("TEST_APP")
    assert app.id == "test_app"


def test_find_by_id_raises_app_not_found(sample_registry_yaml):
    registry = Registry.load(sample_registry_yaml)
    with pytest.raises(AppNotFoundError):
        registry.find_by_id("nonexistent_app")


def test_registry_load_singleton(sample_registry_yaml):
    r1 = Registry.load(sample_registry_yaml)
    r2 = Registry.load(sample_registry_yaml)
    assert r1 is r2


def test_registry_load_fresh_after_reset(sample_registry_yaml):
    r1 = Registry.load(sample_registry_yaml)
    Registry._instance = None
    r2 = Registry.load(sample_registry_yaml)
    assert r1 is not r2


def test_fetch_with_url_calls_download(monkeypatch, tmp_path):
    dest = tmp_path / "output"
    dest.mkdir()
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)

    info = make_app_info(url=AppUrl(source="https://example.com/app.zip"))
    app = App(info)
    result = app.fetch(dest)

    assert result == dest / "test_app"
    assert result.exists()


def test_fetch_with_url_dev_also_uses_download(monkeypatch, tmp_path):
    """URL present in dev mode → still downloads normally."""
    dest = tmp_path / "output"
    dest.mkdir()
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: True)

    info = make_app_info(url=AppUrl(source="https://example.com/app.zip"))
    app = App(info)
    result = app.fetch(dest)
    assert result == dest / "test_app"
    assert result.exists()


def test_fetch_dev_no_url_calls_bundle_app(monkeypatch, tmp_path):
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: True)

    def fake_bundle_app(app_id: str, dest: Path, make_zip: bool = True) -> None:
        (dest / app_id).mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr("qai_hub_apps.registry.base._bundle_app", fake_bundle_app)

    mock_download = MagicMock()
    monkeypatch.setattr("qai_hub_apps.registry.base.download", mock_download)

    info = make_app_info(url=None)
    app = App(info)
    result = app.fetch(tmp_path)

    assert result == tmp_path / "test_app"
    assert result.exists()
    mock_download.assert_not_called()


def test_fetch_dev_no_url_missing_bundler_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: True)
    monkeypatch.setattr("qai_hub_apps.registry.base._bundle_app", None)

    info = make_app_info(url=None)
    app = App(info)
    with pytest.raises(QAIHubAppsError, match=r"qai_hub_apps\._internal"):
        app.fetch(tmp_path)


def test_fetch_prod_no_url_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    info = make_app_info(url=None)
    app = App(info)
    with pytest.raises(QAIHubAppsError):
        app.fetch(tmp_path)


def test_fetch_disable_cli_model_fetch_with_model_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)

    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
        disable_cli_model_fetch=True,
    )
    app = App(info)
    asset = ModelRequest(model_arg="test_model", kind="id")
    with pytest.raises(AppIncompatibleError, match="downloads its model at runtime"):
        app.fetch(tmp_path, model_request=asset)


def test_fetch_disable_cli_model_fetch_without_model_succeeds(monkeypatch, tmp_path):
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)

    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
        disable_cli_model_fetch=True,
    )
    app = App(info)
    result = app.fetch(tmp_path)

    assert result == tmp_path / "test_app"
    assert result.exists()


def test_fetch_model_asset_not_found_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.get_asset_url",
        MagicMock(side_effect=AssetNotFoundError("not found")),
    )

    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
    )
    app = App(info)
    asset = ModelRequest(model_arg="test_model", kind="id")
    with pytest.raises(ModelAssetNotFoundError):
        app.fetch(tmp_path, model_request=asset)


def test_fetch_downloaded_metadata_missing_keys_raises(monkeypatch, tmp_path):
    """A downloaded asset missing required metadata keys points at filing an issue."""
    # metadata.json without the required model_id field.
    bad_meta = _make_fake_download(model_files=["model.onnx"], model_id=None)
    monkeypatch.setattr("qai_hub_apps.registry.base.download", bad_meta)
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.get_asset_url",
        MagicMock(return_value="https://example.com/model.zip"),
    )

    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
    )
    app = App(info)
    asset = ModelRequest(model_arg="test_model", kind="id")
    with pytest.raises(AppIncompatibleError, match="please file an issue"):
        app.fetch(tmp_path, model_request=asset)


def test_fetch_downloaded_model_id_mismatch_raises(monkeypatch, tmp_path):
    """A downloaded asset whose metadata model_id differs from the request is a bug."""
    wrong_id = _make_fake_download(model_files=["model.onnx"], model_id="other_model")
    monkeypatch.setattr("qai_hub_apps.registry.base.download", wrong_id)
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.get_asset_url",
        MagicMock(return_value="https://example.com/model.zip"),
    )

    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
    )
    app = App(info)
    asset = ModelRequest(model_arg="test_model", kind="id")
    with pytest.raises(AppIncompatibleError, match="reports model id 'other_model'"):
        app.fetch(tmp_path, model_request=asset)


def test_fetch_unknown_model_asset_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.get_asset_url",
        MagicMock(side_effect=KeyError("No model exists")),
    )

    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
    )
    app = App(info)
    asset = ModelRequest(model_arg="test_model", kind="id")
    with pytest.raises(ModelAssetNotFoundError):
        app.fetch(tmp_path, model_request=asset)


def test_fetch_model_asset_success(monkeypatch, tmp_path):
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.get_asset_url",
        MagicMock(return_value="https://example.com/model.zip"),
    )

    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
        supported_models=single_model("test_model", path="models/renamed.onnx"),
    )
    app = App(info)
    asset = ModelRequest(model_arg="test_model", kind="id")
    result = app.fetch(tmp_path, model_request=asset)

    import json

    assert result == tmp_path / "test_app"
    assert result.exists()
    assert (result / "models" / "renamed.onnx").exists()
    assert (result / "models" / "LICENSE").exists()
    metadata = json.loads((result / "models" / "metadata.json").read_text())
    assert [f["filename"] for f in metadata["model_files"]] == ["renamed.onnx"]


def test_fetch_unparseable_metadata_raises(monkeypatch, tmp_path):
    def bad_download(url, path, extract=False, quiet=False):
        path.mkdir(parents=True, exist_ok=True)
        if "model" in url:
            (path / "metadata.json").write_text("{not json")
        return path

    monkeypatch.setattr("qai_hub_apps.registry.base.download", bad_download)
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.get_asset_url",
        MagicMock(return_value="https://example.com/model.zip"),
    )
    info = make_app_info(url=AppUrl(source="https://example.com/app.zip"))
    with pytest.raises(AppIncompatibleError, match="Could not parse"):
        App(info).fetch(tmp_path, model_request=ModelRequest(model_arg="test_model"))


def test_fetch_model_failure_leaves_no_dest(monkeypatch, tmp_path):
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.get_asset_url",
        MagicMock(return_value="https://example.com/model.zip"),
    )

    def fail_model_download(
        url: str, path: Path, extract: bool = False, quiet: bool = False
    ) -> Path:
        if "model" in url:
            raise RuntimeError("model download failed")
        path.mkdir(parents=True, exist_ok=True)
        return path

    monkeypatch.setattr("qai_hub_apps.registry.base.download", fail_model_download)

    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
    )
    app = App(info)
    asset = ModelRequest(model_arg="test_model", kind="id")
    with pytest.raises(RuntimeError):
        app.fetch(tmp_path, model_request=asset)

    assert not (tmp_path / "test_app").exists()


def test_fetch_model_asset_not_found_leaves_no_dest(monkeypatch, tmp_path):
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.get_asset_url",
        MagicMock(side_effect=AssetNotFoundError("not found")),
    )

    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
    )
    app = App(info)
    asset = ModelRequest(model_arg="test_model", kind="id")
    with pytest.raises(ModelAssetNotFoundError):
        app.fetch(tmp_path, model_request=asset)

    assert not (tmp_path / "test_app").exists()


def test_fetch_unlisted_asset_file_raises(monkeypatch, tmp_path):
    """Every file in a model asset must be listed in its metadata.json."""
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.download",
        _make_fake_download(extra_files=["model1_onnx/model1.bin"]),
    )
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.get_asset_url",
        MagicMock(return_value="https://example.com/model.zip"),
    )
    app = App(make_app_info(url=AppUrl(source="https://example.com/app.zip")))
    with pytest.raises(
        AppIncompatibleError, match=r"not list: model1_onnx/model1\.bin"
    ):
        app.fetch(tmp_path, model_request=ModelRequest(model_arg="test_model"))
    assert not (tmp_path / "test_app").exists()


def test_fetch_nested_asset_places_files_at_info_yaml_paths(monkeypatch, tmp_path):
    """Assets nest each model file and its sidecars in a folder, as 0.67.0 does.

    A file at the asset root goes next to every component.
    """
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.download",
        _make_fake_download(
            model_files=["encoder_onnx/encoder.onnx", "decoder_onnx/decoder.onnx"],
            supplementary_files=[
                "encoder_onnx/encoder.bin",
                "decoder_onnx/decoder.bin",
                "labels.txt",
            ],
        ),
    )
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.get_asset_url",
        MagicMock(return_value="https://example.com/model.zip"),
    )
    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
        supported_models={
            "components": [
                {
                    "name": "enc",
                    "dst_path": "models/a.onnx",
                    "aihm_model_ids": ["test_model:encoder"],
                },
                {
                    "name": "dec",
                    "dst_path": "weights/b.onnx",
                    "aihm_model_ids": ["test_model:decoder"],
                },
            ]
        },
    )
    app_dir = App(info).fetch(
        tmp_path, model_request=ModelRequest(model_arg="test_model")
    )

    placed = sorted(
        p.relative_to(app_dir).as_posix()
        for p in app_dir.rglob("*")
        if p.is_file() and p.name != MANIFEST_FILENAME
    )
    assert placed == [
        "models/a.onnx",
        "models/enc_metadata.json",
        "models/encoder.bin",
        "models/labels.txt",
        "weights/b.onnx",
        "weights/dec_metadata.json",
        "weights/decoder.bin",
        "weights/labels.txt",
    ]
    assert (app_dir / "weights" / "labels.txt").read_text() == "test_model:labels.txt"
    assert (app_dir / "models" / "a.onnx").read_text() == (
        "test_model:encoder_onnx/encoder.onnx"
    )
    metadata = json.loads((app_dir / "models" / "enc_metadata.json").read_text())
    assert [f["filename"] for f in metadata["model_files"]] == ["a.onnx"]
    assert [f["filename"] for f in metadata["supplementary_files"]] == [
        "encoder.bin",
        "labels.txt",
    ]


def test_fetch_model_missing_metadata_json_raises(monkeypatch, tmp_path):
    """A model asset without metadata.json raises AppIncompatibleError."""
    no_metadata = _make_fake_download(model_files=["model.onnx"], with_metadata=False)
    monkeypatch.setattr("qai_hub_apps.registry.base.download", no_metadata)
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.get_asset_url",
        MagicMock(return_value="https://example.com/model.zip"),
    )

    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
    )
    app = App(info)
    asset = ModelRequest(model_arg="test_model", kind="id")
    with pytest.raises(AppIncompatibleError, match=r"is missing metadata\.json"):
        app.fetch(tmp_path, model_request=asset)


def test_fetch_dest_exists_uses_next_free_path(monkeypatch, tmp_path):
    (tmp_path / "test_app").mkdir()
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)

    info = make_app_info(url=AppUrl(source="https://example.com/app.zip"))
    app = App(info)
    result = app.fetch(tmp_path)

    assert result == tmp_path / "test_app-1"
    assert result.exists()


def test_fetch_dest_exists_overwrite_replaces_in_place(monkeypatch, tmp_path):
    existing = tmp_path / "test_app"
    existing.mkdir()
    (existing / "stale.txt").write_text("old")
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)

    info = make_app_info(url=AppUrl(source="https://example.com/app.zip"))
    app = App(info)
    result = app.fetch(tmp_path, overwrite=True)

    assert result == tmp_path / "test_app"
    assert result.exists()
    assert not (result / "stale.txt").exists()


def test_detail_fields_contains_id_and_type():
    app = App(make_app_info(id="my_app"))
    fields = dict(app.detail_fields())
    assert "ID" in fields
    assert fields["ID"] == "my_app"
    assert "Type" in fields


def test_detail_fields_includes_runtime_when_set():
    app = App(make_app_info())
    fields = dict(app.detail_fields())
    assert "Runtime" in fields


def test_detail_fields_skips_empty_domain():
    app = App(make_app_info(domain=""))
    fields = dict(app.detail_fields())
    assert "Domain" not in fields


def test_detail_fields_includes_supported_devices():
    app = App(make_app_info(supported_devices=[TEST_DEVICE, TEST_DEVICE_2]))
    fields = dict(app.detail_fields())
    assert (
        fields["Supported Devices"] == "Snapdragon X Elite CRD, Dragonwing IQ-9075 EVK"
    )


def test_registry_apps_returns_all(sample_registry_yaml):
    registry = Registry.load(sample_registry_yaml)
    apps = list(registry.apps)
    assert len(apps) == 1
    assert apps[0].id == "test_app"


def test_deprecation_message_none_when_not_deprecated():
    app = App(make_app_info(status="published"))
    assert app.deprecation_message() is None


def test_deprecation_message_default_when_no_notice():
    app = App(make_app_info(status="deprecated"))
    assert app.deprecation_message() == DEFAULT_DEPRECATION_MESSAGE


def test_deprecation_message_uses_notice_when_set():
    app = App(make_app_info(status="deprecated", deprecation_notice="Use foo instead."))
    assert app.deprecation_message() == "Use foo instead."


def test_repr_shows_deprecation_banner():
    app = App(make_app_info(status="deprecated"))
    assert f"DEPRECATED: {DEFAULT_DEPRECATION_MESSAGE}" in repr(app)


def test_repr_omits_deprecation_banner_when_not_deprecated():
    app = App(make_app_info(status="published"))
    assert "DEPRECATED" not in repr(app)


def test_fetch_app_deprecated_warns(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)
    monkeypatch.setattr("qai_hub_apps.configs.registry_yaml._is_dev", lambda: True)
    monkeypatch.setattr("qai_hub_apps.registry.base.is_app_supported", lambda app: True)

    from qai_hub_apps.configs.app_yaml import AppUrl
    from qai_hub_apps.configs.registry_yaml import AppRegistry

    info = make_app_info(
        status="deprecated",
        deprecation_notice="Use foo instead.",
        url=AppUrl(source="https://example.com/app.zip"),
    )
    raw = AppRegistry(schema_version="1.1", min_cli_version="0.0.1", apps=[info])
    registry = Registry(raw)
    registry.fetch_app("test_app", tmp_path)

    assert "Use foo instead." in caplog.text


def test_fetch_ambiguous_model_id_and_path_raises(monkeypatch, tmp_path):
    """A --model value that is both a supported model and an existing path is rejected."""
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)

    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
    )
    app = App(info)
    # An auto-resolved --model that exists as a path and is a supported model id.
    (tmp_path / "test_model").mkdir()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(InvalidArgumentError, match="--model-id or --model-path"):
        app.fetch(tmp_path / "out", model_request=ModelRequest(model_arg="test_model"))


def test_fetch_local_export_dir_places_files(monkeypatch, tmp_path):
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    # get_asset_url must NOT be called for a local export.
    no_call = MagicMock(
        side_effect=AssertionError("get_asset_url should not be called")
    )
    monkeypatch.setattr("qai_hub_apps.registry.base.get_asset_url", no_call)
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)

    export = _make_export_dir(tmp_path, model_files=["model1.onnx"])
    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
        supported_models=single_model("test_model", path="models/a.onnx"),
    )
    app = App(info)
    result = app.fetch(
        tmp_path / "out", model_request=ModelRequest(model_arg=str(export), kind="path")
    )

    assert (result / "models" / "a.onnx").exists()
    # Source export is left untouched (copied).
    assert (export / "model1.onnx").exists()


def test_fetch_local_export_zip_places_files(monkeypatch, tmp_path):
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)

    zip_path = _make_export_dir(tmp_path, model_files=["model1.onnx"], as_zip=True)
    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
    )
    app = App(info)
    result = app.fetch(
        tmp_path / "out",
        model_request=ModelRequest(model_arg=str(zip_path), kind="path"),
    )

    assert (result / "models" / "model.onnx").exists()
    assert (result / "models" / "metadata.json").exists()


def test_fetch_local_export_unsupported_model_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)

    export = _make_export_dir(
        tmp_path, model_files=["model1.onnx"], model_id="other_model"
    )
    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
    )
    app = App(info)
    with pytest.raises(AppIncompatibleError, match="other_model"):
        app.fetch(
            tmp_path / "out",
            model_request=ModelRequest(model_arg=str(export), kind="path"),
        )


def test_fetch_local_export_no_model_id_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)

    export = _make_export_dir(tmp_path, model_files=["model1.onnx"], model_id=None)
    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
    )
    app = App(info)
    with pytest.raises(AppIncompatibleError, match="model_id"):
        app.fetch(
            tmp_path / "out",
            model_request=ModelRequest(model_arg=str(export), kind="path"),
        )


def test_fetch_local_export_missing_metadata_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)

    export = _make_export_dir(
        tmp_path, model_files=["model1.onnx"], with_metadata=False
    )
    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
    )
    app = App(info)
    with pytest.raises(AppIncompatibleError, match=r"metadata.json"):
        app.fetch(
            tmp_path / "out",
            model_request=ModelRequest(model_arg=str(export), kind="path"),
        )


def test_fetch_local_export_nonexistent_path_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)

    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
    )
    app = App(info)
    missing = tmp_path / "does_not_exist"
    with pytest.raises(AppIncompatibleError, match=r"directory or a .zip"):
        app.fetch(
            tmp_path / "out",
            model_request=ModelRequest(model_arg=str(missing), kind="path"),
        )


def test_fetch_local_export_plain_file_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)

    plain = tmp_path / "model.onnx"
    plain.touch()
    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
    )
    app = App(info)
    with pytest.raises(AppIncompatibleError, match=r"directory or a .zip"):
        app.fetch(
            tmp_path / "out",
            model_request=ModelRequest(model_arg=str(plain), kind="path"),
        )


def test_fetch_model_sharing_restricted_hint(monkeypatch, tmp_path):
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    err = AssetNotFoundError("No assets for restricted_model")
    err.model_sharing_restricted = True
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.get_asset_url",
        MagicMock(side_effect=err),
    )

    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
    )
    app = App(info)
    asset = ModelRequest(model_arg="test_model", kind="id")
    with pytest.raises(ModelAssetNotFoundError, match="--model <exported_model_path>"):
        app.fetch(tmp_path / "out", model_request=asset)


def test_fetch_app_unsupported_platform_warns(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)
    monkeypatch.setattr("qai_hub_apps.configs.registry_yaml._is_dev", lambda: True)
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.is_app_supported", lambda app: False
    )

    from qai_hub_apps.configs.app_yaml import AppUrl
    from qai_hub_apps.configs.registry_yaml import AppRegistry

    info = make_app_info(url=AppUrl(source="https://example.com/app.zip"))
    raw = AppRegistry(schema_version="1.1", min_cli_version="0.0.1", apps=[info])
    registry = Registry(raw)
    registry.fetch_app("test_app", tmp_path)

    assert "This app may not be supported on the current device." in caplog.text


def test_ensure_chipset_supported_noop_without_devices(monkeypatch):
    # An app with no supported_devices places no restriction on --chipset.
    monkeypatch.setattr(
        "qai_hub_apps.configs.field_types.resolve_chipset",
        MagicMock(side_effect=AssertionError("should not resolve")),
    )
    app = App(make_app_info(supported_devices=[]))
    app._ensure_chipset_supported("any-chipset")  # no raise


def test_ensure_device_supported_noop_without_devices():
    # An app with no supported_devices places no restriction on --device.
    app = App(make_app_info(supported_devices=[]))
    app._ensure_device_supported("any-device")  # no raise


def test_fetch_unsupported_chipset_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.get_asset_url",
        MagicMock(return_value="https://example.com/model.zip"),
    )
    monkeypatch.setattr(
        "qai_hub_apps.configs.field_types.resolve_chipset",
        lambda chipsets, devices, device: SimpleNamespace(name="chip-1"),
    )

    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
        supported_devices=[TEST_DEVICE],
    )
    app = App(info)
    asset = ModelRequest(model_arg="test_model", kind="id", chipset="chip-2")
    with pytest.raises(AppIncompatibleError, match="Chipset 'chip-2' is not supported"):
        app.fetch(tmp_path, model_request=asset)


def test_fetch_supported_chipset_succeeds(monkeypatch, tmp_path):
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.get_asset_url",
        MagicMock(return_value="https://example.com/model.zip"),
    )
    monkeypatch.setattr(
        "qai_hub_apps.configs.field_types.resolve_chipset",
        lambda chipsets, devices, device: SimpleNamespace(name="chip-1"),
    )

    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
        supported_devices=[TEST_DEVICE],
    )
    app = App(info)
    asset = ModelRequest(model_arg="test_model", kind="id", chipset="chip-1")
    result = app.fetch(tmp_path, model_request=asset)
    assert result == tmp_path / "test_app"


def test_fetch_unsupported_device_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.get_asset_url",
        MagicMock(return_value="https://example.com/model.zip"),
    )

    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
        supported_devices=[TEST_DEVICE],
    )
    app = App(info)
    asset = ModelRequest(
        model_arg="test_model", kind="id", device="Dragonwing IQ-9075 EVK"
    )
    with pytest.raises(
        AppIncompatibleError, match="Device 'Dragonwing IQ-9075 EVK' is not supported"
    ):
        app.fetch(tmp_path, model_request=asset)


@pytest.fixture
def confirm_switch(monkeypatch) -> MagicMock:
    """Approve switch_model's replace prompt."""
    confirm = MagicMock(return_value=True)
    monkeypatch.setattr("qai_hub_apps.registry.base.confirm", confirm)
    return confirm


def test_bundles_matches_recorded_request(monkeypatch, tmp_path):
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.get_asset_url",
        MagicMock(return_value="https://example.com/model.zip"),
    )
    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
    )
    asset = ModelRequest(model_arg="test_model", kind="id")
    app = App(info)
    app_dir = app.fetch(tmp_path / "out", model_request=asset)

    assert app.bundles(app_dir, asset) is True
    assert app.bundles(app_dir, ModelRequest(model_arg="other", kind="id")) is False
    # onnx is not AOT-compiled, so the target does not select the asset.
    assert (
        app.bundles(
            app_dir, ModelRequest(model_arg="test_model", kind="id", device="X")
        )
        is True
    )
    # Nothing recorded at all does not count as bundling the requested model.
    assert app.bundles(tmp_path / "missing", asset) is False


def test_bundles_compares_resolved_chipset_for_aot_runtime(monkeypatch, tmp_path):
    """An AOT runtime's assets are chipset-specific, however the target was named."""
    monkeypatch.setattr(
        "qai_hub_apps.configs.model_asset.device_to_chipset", lambda d: f"chip-of-{d}"
    )
    app = App(make_app_info(runtime="precompiled_qnn_onnx"))
    app_dir = tmp_path / "test_app"
    app_dir.mkdir()
    Manifest(
        models=[
            ModelProvenance(
                model_id="test_model",
                component="model",
                requested=ModelAsset(model_id="test_model", chipset="chip-of-Device A"),
            )
        ]
    ).write(app_dir)

    same = ModelRequest(model_arg="test_model", kind="id", device="Device A")
    assert app.bundles(app_dir, same) is True
    other = ModelRequest(model_arg="test_model", kind="id", device="Device B")
    assert app.bundles(app_dir, other) is False
    # Neither side names a target, so there is nothing to disagree about.
    Manifest(
        models=[
            ModelProvenance(
                model_id="test_model",
                component="model",
                requested=ModelAsset(model_id="test_model"),
            )
        ]
    ).write(app_dir)
    assert app.bundles(app_dir, ModelRequest(model_arg="test_model", kind="id")) is True


def test_switch_model_noop_when_app_absent(tmp_path):
    app = App(make_app_info())
    assert (
        app.switch_model(tmp_path / "missing", ModelRequest(model_arg="m", kind="id"))
        is False
    )


def test_switch_model_noop_when_already_bundled(monkeypatch, tmp_path):
    app = App(make_app_info())
    app_dir = tmp_path / "test_app"
    app_dir.mkdir()
    monkeypatch.setattr(App, "bundles", MagicMock(return_value=True))
    assert (
        app.switch_model(app_dir, ModelRequest(model_arg="test_model", kind="id"))
        is False
    )


def test_switch_model_declined_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.confirm", MagicMock(return_value=False)
    )
    info = make_app_info()
    app_dir = tmp_path / "test_app"
    app_dir.mkdir()
    Manifest(
        models=[ModelProvenance(model_id="old_model", files=["models/old.onnx"])]
    ).write(app_dir)

    with pytest.raises(InvalidArgumentError, match=r"declined.*\(old_model\)"):
        App(info).switch_model(app_dir, ModelRequest(model_arg="test_model", kind="id"))


def test_switch_model_replaces_bundled_model(monkeypatch, tmp_path, confirm_switch):
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.get_asset_url",
        MagicMock(return_value="https://example.com/model.zip"),
    )

    info = make_app_info()
    app = App(info)
    app_dir = tmp_path / "test_app"
    (app_dir / "models").mkdir(parents=True)
    (app_dir / "models" / "stale.onnx").touch()

    assert (
        app.switch_model(app_dir, ModelRequest(model_arg="test_model", kind="id"))
        is True
    )

    confirm_switch.assert_called_once()
    assert (app_dir / "models" / "model.onnx").exists()
    assert (app_dir / "models" / "metadata.json").exists()
    # Unrecorded files predate the manifest, so they are left alone.
    assert (app_dir / "models" / "stale.onnx").exists()


def test_switch_model_removes_previous_model_files(
    monkeypatch, tmp_path, confirm_switch
):
    """Files placed by an earlier model do not survive a switch."""
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.get_asset_url",
        MagicMock(return_value="https://example.com/model.zip"),
    )
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.download",
        _make_fake_download(
            model_files=["a.onnx"], supplementary_files=["a.onnx.data"]
        ),
    )

    info = make_app_info(
        url=AppUrl(source="https://example.com/app.zip"),
        supported_models=single_model(
            "test_model", "other_model", path="models/m.onnx"
        ),
    )
    app = App(info)
    app_dir = app.fetch(
        tmp_path / "out", model_request=ModelRequest(model_arg="test_model", kind="id")
    )
    assert (app_dir / "models" / "a.onnx.data").exists()
    app_file = app_dir / "models" / "app_owned.txt"
    app_file.touch()

    monkeypatch.setattr(
        "qai_hub_apps.registry.base.download",
        _make_fake_download(
            model_files=["b.onnx"],
            supplementary_files=["b.onnx.data"],
            model_id="other_model",
        ),
    )
    # A different model, so the switch is not a no-op.
    app.switch_model(app_dir, ModelRequest(model_arg="other_model", kind="id"))

    assert (app_dir / "models" / "m.onnx").exists()
    assert (app_dir / "models" / "b.onnx.data").exists()
    # The previous model's sidecar is gone; app-owned files are kept.
    assert not (app_dir / "models" / "a.onnx.data").exists()
    assert app_file.exists()


def test_switch_model_removes_previous_model_directory(
    monkeypatch, tmp_path, confirm_switch
):
    """A recorded entry that is a directory is removed wholesale."""
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.get_asset_url",
        MagicMock(return_value="https://example.com/model.zip"),
    )

    info = make_app_info()
    app = App(info)
    app_dir = tmp_path / "test_app"
    (app_dir / "models" / "model.onnx").mkdir(parents=True)
    (app_dir / "models" / "model.onnx" / "weights.bin").touch()
    Manifest(
        models=[ModelProvenance(model_id="test_model", files=["models/model.onnx"])]
    ).write(app_dir)

    app.switch_model(app_dir, ModelRequest(model_arg="test_model", kind="id"))

    assert (app_dir / "models" / "model.onnx").is_file()


def test_switch_model_ignores_unreadable_manifest(
    monkeypatch, tmp_path, confirm_switch
):
    """A corrupt manifest is rewritten rather than failing the switch."""
    monkeypatch.setattr("qai_hub_apps.registry.base.download", fake_download)
    monkeypatch.setattr(
        "qai_hub_apps.registry.base.get_asset_url",
        MagicMock(return_value="https://example.com/model.zip"),
    )

    info = make_app_info()
    app = App(info)
    app_dir = tmp_path / "test_app"
    (app_dir / "models").mkdir(parents=True)
    (app_dir / MANIFEST_FILENAME).write_text("{not json")

    app.switch_model(app_dir, ModelRequest(model_arg="test_model", kind="id"))

    manifest = json.loads((app_dir / MANIFEST_FILENAME).read_text())
    assert sorted(manifest["models"][0]["files"]) == [
        "models/LICENSE",
        "models/metadata.json",
        "models/model.onnx",
    ]


def test_filter_returns_all_apps_for_empty_filter(sample_registry_yaml):
    registry = Registry.load(sample_registry_yaml)
    assert [app.id for app in registry.filter(AppFilter())] == ["test_app"]


def test_filter_returns_only_matching_apps(sample_registry_yaml):
    registry = Registry.load(sample_registry_yaml)
    assert registry.filter(AppFilter(app_types=frozenset({AppType.WINDOWS}))) == []


def test_filter_preserves_registry_order(sample_registry_yaml, tmp_path):
    text = sample_registry_yaml.read_text()
    two_apps = tmp_path / "two.yaml"
    two_apps.write_text(text + text.split("apps:\n")[1].replace("test_app", "z_app"))
    registry = Registry.load(two_apps)
    assert [app.id for app in registry.filter(AppFilter())] == ["test_app", "z_app"]


# --- supported_models (component-level) -------------------------------------

_MP = "test_pipeline"
# Each component in its own folder with a weights sidecar, as ONNX exports ship.
_MP_COMPONENTS = (
    "palm_detector",
    "hand_landmark_detector",
    "canned_gesture_classifier",
)


def _pipeline_metadata() -> dict:
    """Metadata of a three-component ONNX-style asset."""
    return _asset_metadata(
        _MP,
        [f"{c}_onnx/{c}.onnx" for c in _MP_COMPONENTS],
        supplementary_files=[
            {"filename": f"{c}_onnx/{c}.data", "description": ""}
            for c in _MP_COMPONENTS
        ],
    )


def _write_asset(path: Path, metadata: dict) -> Path:
    """Write an extracted model asset: every file *metadata* lists, plus metadata.json."""
    path.mkdir(parents=True, exist_ok=True)
    files = [*metadata["model_files"], *metadata.get("supplementary_files", [])]
    for entry in files:
        target = path / entry["filename"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"{metadata['model_id']}:{entry['filename']}")
    (path / "metadata.json").write_text(json.dumps(metadata))
    return path


def _asset_metadata(model_id: str, model_files: list[str], **extra) -> dict:
    return {
        "model_id": model_id,
        "model_files": [{"filename": f} for f in model_files],
        **extra,
    }


@pytest.fixture
def multi_download(monkeypatch) -> dict[str, dict]:
    """Fake model downloads, keyed by model id; returns the editable asset table."""
    assets: dict[str, dict] = {
        _MP: _pipeline_metadata(),
        "other": _asset_metadata(
            "other",
            ["palm_detector.onnx", "classifier.onnx"],
            supplementary_files=[{"filename": "labels.txt", "description": ""}],
        ),
        "single": _asset_metadata(
            "single",
            ["single.onnx"],
            supplementary_files=[{"filename": "labels.txt", "description": ""}],
        ),
    }
    calls: list[str] = []

    def get_asset_url(*, model: str, **kwargs) -> str:
        return f"https://example.com/model/{model}.zip"

    def download(url: str, path: Path, extract: bool = False, quiet: bool = False):
        if "/model/" not in url:
            path.mkdir(parents=True, exist_ok=True)
            return path
        model_id = url.rsplit("/", 1)[-1].removesuffix(".zip")
        calls.append(model_id)
        return _write_asset(path, assets[model_id])

    monkeypatch.setattr("qai_hub_apps.registry.base.get_asset_url", get_asset_url)
    monkeypatch.setattr("qai_hub_apps.registry.base.download", download)
    monkeypatch.setattr("qai_hub_apps.registry.base._is_dev", lambda: False)
    assets["_calls"] = calls  # type: ignore[assignment]
    return assets


def _gesture_app(
    supplementary_files: list[dict] | None = None, **models: list[str]
) -> App:
    """An app with detector + classifier components."""
    accepted = {
        "detector": [f"{_MP}:palm_detector", "other:palm_detector"],
        "classifier": [f"{_MP}:canned_gesture_classifier", "other:classifier"],
        **models,
    }
    return App(
        make_app_info(
            url=AppUrl(source="https://example.com/app.zip"),
            supported_models={
                "components": [
                    {"name": n, "dst_path": f"models/{n}.onnx", "aihm_model_ids": ids}
                    for n, ids in accepted.items()
                ],
                "supplementary_files": supplementary_files or [],
            },
        )
    )


def test_fetch_places_supplementary_file_at_its_destination(multi_download, tmp_path):
    app = _gesture_app(
        supplementary_files=[{"name": "labels.txt", "dst_path": "assets/labels.txt"}]
    )
    app_dir = app.fetch(tmp_path, ModelRequest(model_arg="other"))

    assert (app_dir / "assets" / "labels.txt").read_text() == "other:labels.txt"
    assert not (app_dir / "models" / "labels.txt").exists()
    meta = json.loads((app_dir / "models" / "detector_metadata.json").read_text())
    assert meta["supplementary_files"][0]["filename"] == "../assets/labels.txt"
    detector = Manifest.load(app_dir).models[0]
    assert "assets/labels.txt" in detector.files


def test_fetch_ambiguous_component_needs_key(multi_download, tmp_path):
    app = _gesture_app(classifier=["other:palm_detector", "other:classifier"])
    with pytest.raises(InvalidArgumentError, match="classifier:other:classifier"):
        app.fetch(tmp_path, ModelRequest(model_arg="detector:other,classifier:other"))

    request = ModelRequest(model_arg="detector:other,classifier:other:classifier")
    app_dir = app.fetch(tmp_path, request, overwrite=True)
    assert (app_dir / "models" / "classifier.onnx").read_text() == (
        "other:classifier.onnx"
    )


def test_fetch_component_given_twice_raises(multi_download, tmp_path):
    with pytest.raises(InvalidArgumentError, match="more than once"):
        _gesture_app().fetch(
            tmp_path, ModelRequest(model_arg="detector:other,detector:other")
        )


def test_fetch_listed_component_missing_from_asset_raises(multi_download, tmp_path):
    app = _gesture_app(classifier=["other:gone"])
    with pytest.raises(AppIncompatibleError, match="has no component 'gone'"):
        app.fetch(tmp_path, ModelRequest(model_arg="other"))


def test_fetch_bare_reference_to_multi_component_asset_raises(multi_download, tmp_path):
    app = _gesture_app(classifier=["other"])
    with pytest.raises(AppIncompatibleError, match="has several components"):
        app.fetch(tmp_path, ModelRequest(model_arg="detector:other,classifier:other"))


def test_fetch_colliding_supplementary_files_raise(multi_download, tmp_path):
    multi_download["single"]["model_files"] = [{"filename": "classifier.onnx"}]
    app = _gesture_app(classifier=["single"])
    request = ModelRequest(model_arg="detector:other,classifier:single")
    with pytest.raises(AppIncompatibleError, match=r"labels\.txt"):
        app.fetch(tmp_path, request)
    assert not (tmp_path / "test_app").exists()


def test_fetch_colliding_metadata_raises(multi_download, tmp_path):
    app = App(
        make_app_info(
            url=AppUrl(source="https://example.com/app.zip"),
            supported_models={
                "components": [
                    {
                        "name": "a",
                        "dst_path": "models/a.onnx",
                        "aihm_model_ids": ["other:palm_detector"],
                    },
                    {
                        "name": "a_x",
                        "dst_path": "models/x.onnx",
                        "aihm_model_ids": ["other:classifier"],
                    },
                ]
            },
        )
    )
    # "a_x_metadata.json" cannot collide with "a_metadata.json"; force a clash
    # through a supplementary file named like a component's metadata.
    multi_download["other"]["supplementary_files"] = [
        {"filename": "a_x_metadata.json", "description": ""}
    ]
    with pytest.raises(AppIncompatibleError, match="metadata would overwrite"):
        app.fetch(tmp_path, ModelRequest(model_arg="other"))


def test_fetch_duplicate_component_keys_in_asset_raise(multi_download, tmp_path):
    multi_download["other"]["model_files"] = [
        {"filename": "a/palm_detector.onnx"},
        {"filename": "b/palm_detector.onnx"},
    ]
    with pytest.raises(AppIncompatibleError, match="more than one file"):
        _gesture_app().fetch(
            tmp_path, ModelRequest(model_arg=f"detector:other,classifier:{_MP}")
        )


def test_fetch_local_path_with_unsupported_model_raises(multi_download, tmp_path):
    export = _write_asset(
        tmp_path / "export", _asset_metadata("single", ["single.onnx"])
    )
    app = _gesture_app(classifier=["other:classifier", "single"])
    with pytest.raises(AppIncompatibleError, match="for component 'detector'"):
        app.fetch(
            tmp_path / "out",
            ModelRequest(model_arg=f"detector:{export},classifier:other"),
        )


def test_resolve_windows_path_is_not_a_component(multi_download, tmp_path):
    app = _gesture_app()
    (sel,) = App(make_app_info()).resolve_model_request(
        ModelRequest(model_arg="C:\\exports\\model", kind="path")
    )
    assert sel.component == "model"
    assert sel.asset.path is not None
    assert sel.asset.path.name.endswith("C:\\exports\\model")
    with pytest.raises(InvalidArgumentError, match="does not name a component"):
        app.resolve_model_request(
            ModelRequest(model_arg="C:\\a,detector:other", kind="path")
        )


def test_resolve_auto_local_path_ignores_target(tmp_path, caplog, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "export").mkdir()
    app = App(make_app_info())
    (sel,) = app.resolve_model_request(
        ModelRequest(model_arg="export", chipset="chip-1")
    )
    assert sel.asset.path == Path("export")
    assert "--chipset is ignored" in caplog.text


def test_bundles_per_component(multi_download, tmp_path):
    app = _gesture_app()
    app_dir = app.fetch(
        tmp_path, ModelRequest(model_arg=f"detector:other,classifier:{_MP}")
    )

    assert app.bundles(
        app_dir, ModelRequest(model_arg=f"detector:other,classifier:{_MP}")
    )
    explicit = (
        f"detector:other:palm_detector,classifier:{_MP}:canned_gesture_classifier"
    )
    assert app.bundles(app_dir, ModelRequest(model_arg=explicit))
    assert not app.bundles(app_dir, ModelRequest(model_arg=_MP))
    # Unresolvable requests are never bundled.
    assert not app.bundles(app_dir, ModelRequest(model_arg="detector:other"))


def test_bundles_false_when_components_change(multi_download, tmp_path):
    app = _gesture_app()
    app_dir = app.fetch(tmp_path, ModelRequest(model_arg=_MP))
    manifest = Manifest.load(app_dir)

    manifest.models = manifest.models[:1]
    manifest.write(app_dir)
    assert not app.bundles(app_dir, ModelRequest(model_arg=_MP))

    manifest = Manifest(
        models=[
            ModelProvenance(model_id=_MP, component="detector"),
            ModelProvenance(model_id=_MP, component="classifier"),
        ]
    )
    manifest.write(app_dir)
    assert not app.bundles(app_dir, ModelRequest(model_arg=_MP))


def test_bundles_false_when_recorded_key_differs(tmp_path):
    app = _gesture_app(classifier=["other:palm_detector", "other:classifier"])
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    Manifest(
        models=[
            ModelProvenance(
                model_id="other",
                component=c,
                component_key="palm_detector",
                requested=ModelAsset(model_id="other"),
            )
            for c in ("detector", "classifier")
        ]
    ).write(app_dir)
    request = ModelRequest(model_arg="detector:other,classifier:other:classifier")
    assert not app.bundles(app_dir, request)
    request = ModelRequest(model_arg="detector:other,classifier:other:palm_detector")
    assert app.bundles(app_dir, request)


def test_default_model_request():
    assert _gesture_app().default_model_request(device="D") == ModelRequest(
        model_arg=f"detector:{_MP}:palm_detector,classifier:{_MP}:canned_gesture_classifier",
        kind="id",
        device="D",
    )
    single = App(make_app_info(models=["m", "n"]))
    assert single.default_model_request() == ModelRequest(
        model_arg="model:m", kind="id"
    )
    nofetch = App(make_app_info(models=["m"], disable_cli_model_fetch=True))
    assert nofetch.default_model_request() is None


def test_supported_models_table_grid():
    table = str(_gesture_app().supported_models_table())
    assert "| Model         | detector      | classifier " in table
    assert "| other         | palm_detector | classifier " in table
    single = str(App(make_app_info(models=["m1", "m2:k"])).supported_models_table())
    assert "Model" not in single.replace("Supported Models", "")
    assert "| m1, m2:k " in single


def test_supported_models_table_marks_single_component_models():
    app = _gesture_app(detector=["yolo"], classifier=["resnet", "other:classifier"])
    table = str(app.supported_models_table())
    assert "| yolo   | ✓        |            |" in table
    assert "| resnet |          | ✓          |" in table
    assert "| other  |          | classifier |" in table
