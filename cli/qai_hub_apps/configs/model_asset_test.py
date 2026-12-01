# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

from pathlib import Path

import pytest

from qai_hub_apps.configs.model_asset import ModelAsset, ModelRequest


def test_str_names_a_local_path():
    assert str(ModelAsset(path=Path("exports/m.zip"))) == "the model at 'exports/m.zip'"


def test_str_names_the_model():
    assert str(ModelAsset(model_id="m")) == "'m'"


def test_str_names_the_target():
    assert str(ModelAsset(model_id="m", device="Device A")) == "'m' for 'Device A'"


def test_chipset_and_device_mutually_exclusive():
    with pytest.raises(ValueError, match="at most one of 'chipset' or 'device'"):
        ModelAsset(model_id="m", chipset="chip-1", device="Device A")


def test_request_str_names_the_model_arg_and_target():
    assert str(ModelRequest(model_arg="a:m1,b:m2")) == "'a:m1,b:m2'"
    assert str(ModelRequest(model_arg="m", chipset="chip-1")) == "'m' for 'chip-1'"


def test_request_chipset_and_device_mutually_exclusive():
    with pytest.raises(ValueError, match="at most one of 'chipset' or 'device'"):
        ModelRequest(model_arg="m", chipset="chip-1", device="Device A")
