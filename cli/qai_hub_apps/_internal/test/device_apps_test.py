# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""On-device app tests driven by the CLI and QDC.

Three stages, run in order by name prefix (test_1_, test_2_, test_3_):
  1. Fetch  — downloads app + model via `qai-hub-apps fetch`
  2. Build  — builds the app from the fetched source
  3. Device — submits the built app to QDC, where the device installs the CLI and
              runs `qai-hub-apps test --app-path`

The device always installs a bundled CLI wheel (deps resolved from PyPI, which every QDC
device can reach) plus the bundled registry. --cli-source selects how the host obtains
the wheel: source (built from this checkout, the default), s3 (nightly index), or prod
(PyPI).

Usage:
  pytest -m device_test --model-selection first --test-stage fetch
  pytest -m device_test --model-selection first --test-stage build
  pytest -m device_test --model-selection first --test-stage all --qdc-token $QDC_API_TOKEN
  pytest -m device_test --model-selection first --test-stage all --qdc-token $QDC_API_TOKEN --cli-source s3 --cli-version <ver>
  pytest -m device_test --model-selection first --test-stage all --qdc-token $QDC_API_TOKEN --device "Arduino VENTUNO Q"
"""

from __future__ import annotations

import os
import random
import re
import subprocess
from pathlib import Path

import pytest
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_fixed

from qai_hub_apps._internal.configs.info_yaml import AppInfoInternal, AppType
from qai_hub_apps.configs.field_types import Device

pytestmark = pytest.mark.device_test

# Printed (stdout, exit 1) by qai-hub-models when a model has no public pre-compiled assets
_LICENSING_RESTRICTED_MSG = "are available due to licensing restrictions"


def _fetch_failed_on_licensing(err: BaseException) -> bool:
    return isinstance(err, subprocess.CalledProcessError) and (
        _LICENSING_RESTRICTED_MSG in (err.stdout or "")
    )


def _run_streamed(cmd: list[str], env: dict[str, str] | None = None) -> None:
    """Run ``cmd``, streaming its combined stdout/stderr live.

    Raises ``CalledProcessError`` (with captured output) on a non-zero exit.
    """
    output = []
    with subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            output.append(line)

    if proc.returncode != 0:
        raise subprocess.CalledProcessError(
            proc.returncode, cmd, output="".join(output)
        )


@retry(
    reraise=True,
    stop=stop_after_attempt(2),
    retry=retry_if_exception(_fetch_failed_on_licensing),
)
def _run_fetch(fetch_cmd: list[str]) -> None:
    """Run ``qai-hub-apps fetch``, retrying licensing-restricted models internally.

    On a licensing-restricted failure the retry sets
    ``QAIHM_CLI_USE_INTERNAL_RELEASES=1`` so the CLI pulls the internal release;
    any other failure is not retried.
    """
    env = os.environ.copy()
    # tenacity attaches .statistics to the wrapper at runtime; not in its stubs.
    if _run_fetch.statistics["attempt_number"] > 1:  # type: ignore[attr-defined]
        env["QAIHM_CLI_USE_INTERNAL_RELEASES"] = "1"
    _run_streamed(fetch_cmd, env=env)


@retry(reraise=True, wait=wait_fixed(30), stop=stop_after_attempt(2))
def _run_build(build_cmd: list[str]) -> None:
    """Run ``qai-hub-apps build``, retrying once on failure.

    ``build`` is experimental, so it is enabled via QAI_HUB_APPS_EXPERIMENTAL.
    The retry adds --clean to clear up partial build state from previous attempt.
    """
    # tenacity attaches .statistics to the wrapper at runtime; not in its stubs.
    if _run_build.statistics["attempt_number"] > 1 and (  # type: ignore[attr-defined]
        "--clean" not in build_cmd
    ):
        build_cmd = [*build_cmd, "--clean"]
    env = os.environ.copy()
    env["QAI_HUB_APPS_EXPERIMENTAL"] = "1"
    _run_streamed(build_cmd, env=env)


def _resolve_device(app_info: AppInfoInternal, device_override: str | None) -> Device:
    """Return the device to test ``app_info`` on, preferring ``device_override``.

    Parameters
    ----------
    app_info
        The app under test.
    device_override
        Device name from --device, or None to use the app's tested device.

    Returns
    -------
    Device
        The resolved device.
    """
    if device_override:
        return Device(device_override)
    tested_device = app_info.tested_device
    if tested_device is None:
        pytest.fail(f"No supported_devices defined in {app_info.id}/info.yaml")
    assert tested_device is not None
    return tested_device


def _safe_name(model_spec: str) -> str:
    """*model_spec* with characters unsafe in file and job names replaced."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model_spec)


def _select_models(app_info: AppInfoInternal, mode: str) -> list[str]:
    """Return the ``component:model,...`` specs to test *app_info* with.

    ``first`` uses each component's first listed model, ``random`` a random
    combination, and ``all`` every combination of component models.
    """
    # Apps with disable_cli_model_fetch download their model at runtime; the model is
    # never fetched, so yield a single param to avoid redundant fetch/build/device runs.
    if app_info.disable_cli_model_fetch:
        return ["no_model"]
    combos = list(app_info.supported_models.combinations())
    if mode == "first":
        combos = combos[:1]
    elif mode == "random":
        combos = [random.choice(combos)]
    return [",".join(f"{c}:{ref}" for c, ref in combo.items()) for combo in combos]


def _build_params(model_selection: str) -> list[tuple[AppInfoInternal, str]]:
    """Build (app_info, model_spec) pairs from the CLI registry.

    Uses Registry.load() from CLI. For each app in the registry, loads the full AppInfoInternal from
    the local apps/<id>/info.yaml to access internal fields.
    """
    from qai_hub_apps.registry import (
        Registry,  # lazy import, CLI not required for other tests
    )

    params: list[tuple[AppInfoInternal, str]] = []
    for app in Registry.load().apps:
        app_info, _ = AppInfoInternal.from_app(app.id)
        params.extend(
            (app_info, model_spec)
            for model_spec in _select_models(app_info, model_selection)
        )
    return params


def _param_id(val: tuple[AppInfoInternal, str]) -> str:
    app_info, model_spec = val
    return f"{app_info.id}-{model_spec}"


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Parametrize app_to_test using the --model-selection CLI option.

    Only fires for test functions that declare the `app_to_test` fixture.
    """
    if "app_to_test" not in metafunc.fixturenames:
        return
    model_selection = metafunc.config.getoption("--model-selection")
    if model_selection is None:
        markexpr = getattr(metafunc.config.option, "markexpr", "") or ""
        if "device_test" in markexpr or not markexpr:
            raise ValueError(
                "--model-selection is required when running device tests "
                "(choices: first, random, all)"
            )
        return
    params = _build_params(model_selection)
    metafunc.parametrize("app_to_test", params, ids=[_param_id(p) for p in params])


@pytest.fixture(scope="session")
def fetched_dirs() -> dict[tuple[str, str], Path]:
    """Maps (app_id, model_spec) -> fetched app directory."""
    return {}


@pytest.fixture(scope="session")
def built_dirs() -> dict[tuple[str, str], Path]:
    """Maps (app_id, model_spec) -> ready-to-test app directory."""
    return {}


def test_1_fetch_app(
    app_to_test: tuple[AppInfoInternal, str],
    tmp_path_factory: pytest.TempPathFactory,
    fetched_dirs: dict,
    device_override: str | None,
) -> None:
    """Fetch app + model via qai-hub-apps CLI."""
    app_info, model_spec = app_to_test

    if app_info.skip_test:
        pytest.skip(app_info.skip_test)
    device = _resolve_device(app_info, device_override)

    out_parent = tmp_path_factory.mktemp(f"{app_info.id}__{_safe_name(model_spec)}")
    fetch_cmd = [
        "qai-hub-apps",
        "fetch",
        app_info.id,
        "--output-dir",
        str(out_parent),
    ]
    # Apps with disable_cli_model_fetch download their model at runtime — fetching
    # with --model errors, so omit it.
    if not app_info.disable_cli_model_fetch:
        fetch_cmd += [
            "--model",
            model_spec,
            "--device",
            device.reference_device_name,
        ]
    _run_fetch(fetch_cmd)
    fetched_dirs[(app_info.id, model_spec)] = out_parent / app_info.id


def test_2_build_app(
    app_to_test: tuple[AppInfoInternal, str],
    fetched_dirs: dict,
    built_dirs: dict,
    test_stage: str,
    use_docker: bool,
) -> None:
    """Build the fetched app via the qai-hub-apps CLI."""
    app_info, model_spec = app_to_test

    if test_stage == "fetch":
        pytest.skip("--test-stage=fetch; skipping build stage")

    app_dir = fetched_dirs.get((app_info.id, model_spec))
    if app_dir is None:
        pytest.skip("Fetch stage did not succeed or was skipped")

    assert app_dir is not None
    # Build in place from the already-fetched dir (--app-path; model already fetched).
    build_cmd = ["qai-hub-apps", "build", "--app-path", str(app_dir)]
    if not use_docker:
        build_cmd.append("--no-docker")
    _run_build(build_cmd)

    built_dirs[(app_info.id, model_spec)] = app_dir


def test_3_on_device_app(
    app_to_test: tuple[AppInfoInternal, str],
    built_dirs: dict,
    qdc_token: str | None,
    test_stage: str,
    use_docker: bool,
    cli_version: str | None,
    cli_bundle: tuple[str, str] | None,
    device_override: str | None,
    save_bundle_dir: str | None,
) -> None:
    """Submit app to QDC for on-device execution."""
    app_info, model_spec = app_to_test

    if test_stage in ("fetch", "build"):
        pytest.skip(f"--test-stage={test_stage}; skipping on-device stage")

    if not cli_bundle:
        pytest.fail(
            "On-device tests require a CLI wheel + registry; none was produced (see the "
            "cli_bundle fixture / --cli-wheel)."
        )

    app_dir = built_dirs.get((app_info.id, model_spec))
    if app_dir is None:
        pytest.skip("Build stage did not succeed or was skipped")

    if not qdc_token:
        pytest.fail("--qdc-token is required for on-device tests")

    device = _resolve_device(app_info, device_override).reference_device_name

    # Windows apps run natively on-device (no Windows container), even though the host
    # build can use Docker.
    if use_docker and app_info.app_type == AppType.WINDOWS:
        print("Windows app runs natively on-device; ignoring --docker.")
        use_docker = False

    assert qdc_token is not None
    assert app_dir is not None
    assert cli_bundle is not None

    from qai_hub_apps._internal.qdc.app_test_job import (  # lazy import, QDC SDK not required for other tests
        submit_app_bundle_to_qdc_device,
    )

    cli_wheel, registry_path = cli_bundle
    success = submit_app_bundle_to_qdc_device(
        api_token=qdc_token,
        device=device,
        app_dir=app_dir,
        model_spec=model_spec,
        use_docker=use_docker,
        cli_version=cli_version,
        cli_wheel=cli_wheel,
        registry_path=registry_path,
        job_name=f"{app_info.id}-{_safe_name(model_spec)}",
        save_bundle_dir=save_bundle_dir,
    )
    assert success, f"QDC job failed for {app_info.id} with model {model_spec}"
