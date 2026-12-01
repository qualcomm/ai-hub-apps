# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from qai_hub_apps.configs.app_yaml import (
    AppInfo,
    AppLanguage,
    AppType,
    AppUrl,
    ComponentRef,
)

_REQUIRED_FIELDS: dict = dict(
    name="My App",
    id="my_app",
    status="published",
    headline="Short headline",
    description="Longer description",
    domain="Audio",
    use_case="Speech Recognition",
    app_repo_url="https://github.com/test/app",
    app_type="ubuntu",
    runtime="onnx",
    precisions=["float"],
    supported_models={
        "components": [
            {
                "name": "model",
                "dst_path": "models/model.onnx",
                "aihm_model_ids": ["whisper_base"],
            }
        ]
    },
)


def test_app_info_required_fields():
    info = AppInfo(**_REQUIRED_FIELDS)
    assert info.name == "My App"
    assert info.id == "my_app"
    assert info.app_type == AppType.UBUNTU
    assert info.runtime == ["onnx"]
    assert info.model_ids == ["whisper_base"]
    assert info.precisions == ["float"]


def test_app_info_optional_url_defaults_none():
    info = AppInfo(**_REQUIRED_FIELDS)
    assert info.url is None


def test_app_info_url_when_provided():
    info = AppInfo(**_REQUIRED_FIELDS, url=AppUrl(source="https://example.com/app.zip"))
    assert info.url is not None
    assert info.url.source == "https://example.com/app.zip"


def test_app_info_optional_languages_defaults_empty():
    info = AppInfo(**_REQUIRED_FIELDS)
    assert info.languages == []


def test_supported_devices_accepts_names():
    info = AppInfo.model_validate(
        {
            **_REQUIRED_FIELDS,
            "supported_devices": [
                "Snapdragon X Elite CRD",
                "Dragonwing IQ-9075 EVK",
            ],
        }
    )
    assert info.supported_devices == [
        "Snapdragon X Elite CRD",
        "Dragonwing IQ-9075 EVK",
    ]


def test_supported_devices_rejects_unknown_device():
    with pytest.raises(ValidationError):
        AppInfo.model_validate(
            {**_REQUIRED_FIELDS, "supported_devices": ["Not A Real Device"]}
        )


def test_supported_devices_non_list_raises():
    with pytest.raises(ValidationError):
        AppInfo.model_validate(
            {**_REQUIRED_FIELDS, "supported_devices": "Snapdragon X Elite CRD"}
        )


def test_app_url_source_field():
    url = AppUrl(source="https://example.com/source.zip")
    assert url.source == "https://example.com/source.zip"


def test_app_type_enum_values():
    assert AppType("android") == AppType.ANDROID
    assert AppType("windows") == AppType.WINDOWS
    assert AppType("ubuntu") == AppType.UBUNTU


def test_app_language_enum_values():
    assert AppLanguage("Python") == AppLanguage.PYTHON
    assert AppLanguage("C++") == AppLanguage.CPP
    assert AppLanguage("Java") == AppLanguage.JAVA
    assert AppLanguage("Kotlin") == AppLanguage.KOTLIN
    assert AppLanguage("Go") == AppLanguage.GO


def test_extra_fields_ignored():
    info = AppInfo.model_validate(
        {**_REQUIRED_FIELDS, "unknown_field": "should_be_ignored"}
    )
    assert not hasattr(info, "unknown_field")


def test_from_yaml_loads_valid_file(tmp_path: Path):
    content = """\
name: My App
id: my_app
status: published
headline: Short headline
description: Longer description
domain: Audio
use_case: Speech Recognition
app_repo_url: https://github.com/test/app
app_type: ubuntu
runtime: onnx
supported_models:
  components:
    - name: model
      dst_path: models/model.onnx
      aihm_model_ids: [whisper_base]
precisions: [float]
languages: [Python]
"""
    p = tmp_path / "app.yaml"
    p.write_text(content)
    info = AppInfo.from_yaml(p)
    assert info.id == "my_app"
    assert AppLanguage.PYTHON in info.languages


def test_from_yaml_missing_required_field_raises(tmp_path: Path):
    # `runtime` is required — omitting it should raise a ValidationError
    content = """\
name: My App
id: my_app
status: published
headline: Short headline
description: Longer description
domain: Audio
use_case: Speech Recognition
app_repo_url: https://github.com/test/app
app_type: ubuntu
supported_models:
  components:
    - name: model
      dst_path: models/model.onnx
      aihm_model_ids: [whisper_base]
precisions: [float]
"""
    p = tmp_path / "app.yaml"
    p.write_text(content)
    with pytest.raises(ValidationError):
        AppInfo.from_yaml(p)


def test_from_yaml_invalid_enum_value_raises(tmp_path: Path):
    # `app_type` must be one of android/windows/ubuntu
    content = """\
name: My App
id: my_app
status: published
headline: Short headline
description: Longer description
domain: Audio
use_case: Speech Recognition
app_repo_url: https://github.com/test/app
app_type: not_a_real_platform
runtime: [onnx]
supported_models:
  components:
    - name: model
      dst_path: models/model.onnx
      aihm_model_ids: [whisper_base]
precisions: [float]
"""
    p = tmp_path / "app.yaml"
    p.write_text(content)
    with pytest.raises(ValidationError):
        AppInfo.from_yaml(p)


_SUPPORTED_MODELS: list = [
    {
        "name": "encoder",
        "dst_path": "models/encoder.onnx",
        "aihm_model_ids": ["whisper_base:encoder", "whisper_small:encoder"],
    },
    {
        "name": "decoder",
        "dst_path": "models/decoder.onnx",
        "aihm_model_ids": ["whisper_base:decoder"],
    },
]


def _component(name: str, path: str, *model_ids: str) -> dict:
    return {"name": name, "dst_path": path, "aihm_model_ids": list(model_ids)}


def _with_supported_models(
    components: list, supplementary_files: list | None = None, **extra
) -> dict:
    supported: dict = {"components": components}
    if supplementary_files is not None:
        supported["supplementary_files"] = supplementary_files
    return {**_REQUIRED_FIELDS, "supported_models": supported, **extra}


def test_supported_models_parses_and_round_trips():
    info = AppInfo.model_validate(_with_supported_models(_SUPPORTED_MODELS))
    assert info.supported_models is not None
    ref = info.supported_models.models["encoder"][0]
    assert ref == ComponentRef(model_id="whisper_base", component_key="encoder")
    assert info.model_ids == ["whisper_base", "whisper_small"]
    data = info.model_dump(mode="json")
    assert AppInfo.model_validate(data) == info
    assert data["supported_models"] == {
        "components": _SUPPORTED_MODELS,
        "supplementary_files": [],
    }


@pytest.mark.parametrize("value", ["", ":key", "model:", "a:b:", "a:b:x||y", "a:b:c:d"])
def test_component_ref_rejects_malformed(value):
    with pytest.raises(ValidationError, match="Invalid model reference"):
        ComponentRef.model_validate(value)


@pytest.mark.parametrize(
    ("supported", "match"),
    [
        ([], "must not be empty"),
        (
            [_component("a", "m/a.onnx", "x"), _component("a", "m/b.onnx", "x")],
            "names must be unique",
        ),
        ([_component("a", "m/a.onnx")], "aihm_model_ids must not be empty"),
        (
            [_component("a", "m/a.onnx", "whisper_base", "whisper_base")],
            "duplicate entries",
        ),
        (
            [
                _component("a", "m/a.onnx", "whisper_base"),
                _component("b", "m/a.onnx", "whisper_base"),
            ],
            "paths must be unique",
        ),
    ],
)
def test_supported_models_validation(supported, match):
    with pytest.raises(ValidationError, match=match):
        AppInfo.model_validate(_with_supported_models(supported))


@pytest.mark.parametrize(
    ("supplementary_files", "match"),
    [
        ([{"name": "x/labels.txt", "dst_path": "a/labels.txt"}], "must be a file name"),
        ([{"name": "labels.txt", "dst_path": ""}], "needs a destination path"),
        (
            [
                {"name": "labels.txt", "dst_path": "a/labels.txt"},
                {"name": "labels.txt", "dst_path": "b/labels.txt"},
            ],
            "names must be unique",
        ),
        (
            [{"name": "labels.txt", "dst_path": "m/a.onnx"}],
            "destinations must be unique",
        ),
    ],
)
def test_supplementary_files_validation(supplementary_files, match):
    components = [_component("a", "m/a.onnx", "whisper_base")]
    with pytest.raises(ValidationError, match=match):
        AppInfo.model_validate(_with_supported_models(components, supplementary_files))


def test_disable_cli_model_fetch_requires_no_paths():
    with pytest.raises(ValidationError, match="leave out every"):
        AppInfo.model_validate(
            _with_supported_models(_SUPPORTED_MODELS, disable_cli_model_fetch=True)
        )


def test_empty_path_requires_disable_cli_model_fetch():
    supported = [{"name": "llm", "aihm_model_ids": ["qwen3_4b"]}]
    with pytest.raises(ValidationError, match="needs a destination path"):
        AppInfo.model_validate(_with_supported_models(supported))
