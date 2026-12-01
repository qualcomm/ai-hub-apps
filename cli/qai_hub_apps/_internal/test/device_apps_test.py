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

The qai-hub-apps CLI to test is installed once per session into a fresh venv by
tools/ci/install_cli.{sh,ps1}, per --cli-source (source: editable from this checkout,
the default; s3: nightly index; prod: PyPI) and --cli-version. Everything about the apps
comes from it: the test params from its registry, each selected app's info.yaml from the
source it fetches, and the fetch/build commands. The device installs that same CLI's
wheel (deps resolved from PyPI, which every QDC device can reach) and registry.

Usage:
  pytest -m device_test --model-selection first --test-stage fetch
  pytest -m device_test --model-selection first --test-stage build
  pytest -m device_test --model-selection first --test-stage all --qdc-token $QDC_API_TOKEN
  pytest -m device_test --model-selection first --test-stage all --qdc-token $QDC_API_TOKEN --cli-source s3 --cli-version <ver>
  pytest -m device_test --model-selection first --test-stage fetch -k chatapp_android
  pytest -m device_test --model-selection first --test-stage all --qdc-token $QDC_API_TOKEN --device "Arduino VENTUNO Q"
"""

from __future__ import annotations

import functools
import json
import os
import random
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import pytest
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_fixed

from qai_hub_apps._internal.configs.info_yaml import AppInfoInternal, AppType
from qai_hub_apps._internal.test.conftest import installed_cli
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


def _select_models(app: dict[str, Any], mode: str) -> list[str]:
    """Return the ``component:model,...`` specs to test *app* with.

    ``first`` uses each component's first listed model, ``random`` a random
    combination, and ``all`` every combination of component models.
    """
    # Apps with disable_cli_model_fetch download their model at runtime; the model is
    # never fetched, so yield a single param to avoid redundant fetch/build/device runs.
    if app["disable_cli_model_fetch"]:
        return ["no_model"]
    specs = app["model_specs"]
    if mode == "first":
        return specs[:1]
    if mode == "random":
        return [random.choice(specs)]
    return specs


def _cli_executable(cli_python: str) -> str:
    """The ``qai-hub-apps`` executable installed next to *cli_python*."""
    name = "qai-hub-apps.exe" if os.name == "nt" else "qai-hub-apps"
    return str(Path(cli_python).parent / name)


def _registry_apps(cli_python: str) -> list[dict[str, Any]]:
    """The apps in the CLI's registry, with the fields params need."""
    # -I keeps the cwd (this package's dir) off sys.path, so the CLI imports only from
    # its own venv.
    out = subprocess.run(
        [
            cli_python,
            "-I",
            "-c",
            "import json; from qai_hub_apps.registry import Registry; "
            "print(json.dumps([{'id': a.id, 'model_specs': [','.join(f'{c}:{r}' "
            "for c, r in combo.items()) for combo in a.supported_models.combinations()], "
            "'disable_cli_model_fetch': a.disable_cli_model_fetch} "
            "for a in Registry.load().apps]))",
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout
    return json.loads(out.strip().splitlines()[-1])


@functools.cache
def _load_app_info(cli_python: str, app_id: str) -> AppInfoInternal:
    """Fetch *app_id*'s source with the CLI and load its bundled info.yaml."""
    with tempfile.TemporaryDirectory(prefix=f"qaiha-{app_id}-info-") as out_dir:
        _run_streamed(
            [_cli_executable(cli_python), "fetch", app_id, "--output-dir", out_dir]
        )
        return AppInfoInternal.from_app(Path(out_dir) / app_id)[0]


def _build_params(model_selection: str, cli_python: str) -> list[tuple[str, str]]:
    """Build (app_id, model_spec) pairs from the CLI's registry.

    Only registry fields are needed here, so collection fetches nothing and -k
    deselects as usual; each selected test loads its app's info.yaml lazily.
    """
    return [
        (app["id"], model_spec)
        for app in _registry_apps(cli_python)
        for model_spec in _select_models(app, model_selection)
    ]


def _param_id(val: tuple[str, str]) -> str:
    app_id, model_spec = val
    return f"{app_id}-{model_spec}"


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
    params = _build_params(model_selection, installed_cli(metafunc.config)[0])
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
    app_to_test: tuple[str, str],
    tmp_path_factory: pytest.TempPathFactory,
    fetched_dirs: dict,
    device_override: str | None,
    cli_python: str,
) -> None:
    """Fetch app + model via the qai-hub-apps CLI."""
    app_id, model_spec = app_to_test
    app_info = _load_app_info(cli_python, app_id)

    if app_info.skip_test:
        pytest.skip(app_info.skip_test)
    device = _resolve_device(app_info, device_override)

    out_parent = tmp_path_factory.mktemp(f"{app_info.id}__{_safe_name(model_spec)}")
    fetch_cmd = [
        _cli_executable(cli_python),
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
    app_to_test: tuple[str, str],
    fetched_dirs: dict,
    built_dirs: dict,
    test_stage: str,
    use_docker: bool,
    cli_python: str,
) -> None:
    """Build the fetched app via the qai-hub-apps CLI."""
    app_id, model_spec = app_to_test

    if test_stage == "fetch":
        pytest.skip("--test-stage=fetch; skipping build stage")

    app_dir = fetched_dirs.get((app_id, model_spec))
    if app_dir is None:
        pytest.skip("Fetch stage did not succeed or was skipped")

    assert app_dir is not None
    # Build in place from the already-fetched dir (--app-path; model already fetched).
    build_cmd = [_cli_executable(cli_python), "build", "--app-path", str(app_dir)]
    if not use_docker:
        build_cmd.append("--no-docker")
    _run_build(build_cmd)

    built_dirs[(app_id, model_spec)] = app_dir


def test_3_on_device_app(
    app_to_test: tuple[str, str],
    built_dirs: dict,
    qdc_token: str | None,
    test_stage: str,
    use_docker: bool,
    cli_version: str | None,
    cli_bundle: tuple[str, str] | None,
    device_override: str | None,
    save_bundle_dir: str | None,
    cli_python: str,
) -> None:
    """Submit app to QDC for on-device execution."""
    app_id, model_spec = app_to_test

    if test_stage in ("fetch", "build"):
        pytest.skip(f"--test-stage={test_stage}; skipping on-device stage")

    if not cli_bundle:
        pytest.fail(
            "On-device tests require a CLI wheel + registry; none was produced (see the "
            "cli_bundle fixture)."
        )

    app_dir = built_dirs.get((app_id, model_spec))
    if app_dir is None:
        pytest.skip("Build stage did not succeed or was skipped")

    if not qdc_token:
        pytest.fail("--qdc-token is required for on-device tests")

    app_info = _load_app_info(cli_python, app_id)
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
