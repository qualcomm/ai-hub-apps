# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from qai_hub_apps._internal.utils.paths import REPOSITORY_ROOT


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--model-selection",
        default=None,
        choices=["first", "random", "all"],
        help="Which model(s) to test per app: first, random, or all (required for device_test)",
    )
    parser.addoption(
        "--qdc-token",
        default=None,
        help="QDC API token for on-device test submission",
    )
    parser.addoption(
        "--test-stage",
        default="all",
        choices=["fetch", "build", "all"],
        help="Furthest stage to run: fetch, build, or all (includes on-device QDC submission)",
    )
    parser.addoption(
        "--no-docker",
        action="store_true",
        default=False,
        help="Build natively on the host instead of inside a Docker container",
    )
    parser.addoption(
        "--device",
        default=None,
        help="Hub device name to fetch assets for and run on (default: the app's "
        "tested device)",
    )
    parser.addoption(
        "--cli-version",
        default=None,
        help="qai-hub-apps CLI version to test (required for s3/prod)",
    )
    parser.addoption(
        "--cli-source",
        default="source",
        choices=["source", "s3", "prod"],
        help="Where to install the qai-hub-apps CLI to test from: source (editable from "
        "this checkout, default), s3 (nightly index), or prod (PyPI)",
    )
    parser.addoption(
        "--save-bundle-dir",
        default=None,
        help="Copy the uploaded test.zip bundle to this directory; if omitted, "
        "no bundle is saved",
    )


_INSTALLED_CLI = pytest.StashKey[tuple[str, str]]()


def _install_cli(source: str, version: str | None) -> tuple[str, str]:
    root = Path(tempfile.mkdtemp(prefix="qaiha-cli-"))
    venv, wheel_dir = root / "venv", root / "wheel"
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    if os.name == "nt":
        python = venv / "Scripts" / "python.exe"
        cmd = [
            shutil.which("pwsh") or "powershell",
            "-NoProfile",
            "-File",
            str(REPOSITORY_ROOT / "tools" / "ci" / "install_cli.ps1"),
            "-Source",
            source,
            "-Venv",
            str(venv),
            "-WheelDir",
            str(wheel_dir),
            "-Extras",
            "dev",
        ]
        cmd += ["-Version", version] if version else []
    else:
        python = venv / "bin" / "python"
        cmd = [
            "bash",
            str(REPOSITORY_ROOT / "tools" / "ci" / "install_cli.sh"),
            "--source",
            source,
            "--venv",
            str(venv),
            "--wheel-dir",
            str(wheel_dir),
            "--extras",
            "dev",
        ]
        cmd += ["--version", version] if version else []
    subprocess.run(cmd, check=True)
    (wheel,) = glob.glob(str(wheel_dir / "qai_hub_apps-*.whl"))
    return str(python), wheel


def installed_cli(config: pytest.Config) -> tuple[str, str]:
    """Install the qai-hub-apps CLI to test into a fresh venv, once per session.

    Uses tools/ci/install_cli.{sh,ps1} with --cli-source/--cli-version and the dev
    extra. Returns the venv's Python and the installed version's wheel, which the QDC
    device installs.
    """
    if _INSTALLED_CLI not in config.stash:
        config.stash[_INSTALLED_CLI] = _install_cli(
            config.getoption("--cli-source"), config.getoption("--cli-version")
        )
    return config.stash[_INSTALLED_CLI]


def _cli_version_line(cli_python: str) -> str:
    try:
        version = subprocess.run(
            [
                cli_python,
                "-I",
                "-c",
                "from qai_hub_apps import __version__; print(__version__)",
            ],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        version = f"unknown ({e})"
    return f"qai-hub-apps CLI: {version} ({cli_python})"


def pytest_terminal_summary(
    terminalreporter: pytest.TerminalReporter, config: pytest.Config
) -> None:
    # Only once collection has installed the CLI; other suites here install none.
    if _INSTALLED_CLI not in config.stash:
        return
    terminalreporter.section("qai-hub-apps CLI")
    terminalreporter.write_line(_cli_version_line(config.stash[_INSTALLED_CLI][0]))


@pytest.fixture(scope="session")
def cli_python(request: pytest.FixtureRequest) -> str:
    return installed_cli(request.config)[0]


@pytest.fixture(scope="session")
def model_selection(request: pytest.FixtureRequest) -> str:
    return request.config.getoption("--model-selection")


@pytest.fixture(scope="session")
def qdc_token(request: pytest.FixtureRequest) -> str | None:
    return request.config.getoption("--qdc-token")


@pytest.fixture(scope="session")
def test_stage(request: pytest.FixtureRequest) -> str:
    return request.config.getoption("--test-stage")


@pytest.fixture(scope="session")
def use_docker(request: pytest.FixtureRequest) -> bool:
    return not request.config.getoption("--no-docker")


@pytest.fixture(scope="session")
def device_override(request: pytest.FixtureRequest) -> str | None:
    return request.config.getoption("--device")


@pytest.fixture(scope="session")
def cli_version(request: pytest.FixtureRequest) -> str | None:
    return request.config.getoption("--cli-version")


@pytest.fixture(scope="session")
def save_bundle_dir(request: pytest.FixtureRequest) -> str | None:
    return request.config.getoption("--save-bundle-dir")


@pytest.fixture(scope="session")
def cli_bundle(
    request: pytest.FixtureRequest, test_stage: str
) -> tuple[str, str] | None:
    """The (wheel, registry) the device installs: the tested CLI's wheel and registry.

    Returns None when the on-device stage is skipped.
    """
    if test_stage in ("fetch", "build"):
        return None
    cli_python, wheel = installed_cli(request.config)
    registry = (
        subprocess.run(
            [
                cli_python,
                "-I",
                "-c",
                "from qai_hub_apps import __version__; "
                "from qai_hub_apps.registry.remote import ensure_registry; "
                "print(ensure_registry(__version__))",
            ],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        .stdout.strip()
        .splitlines()[-1]
    )
    return wheel, registry
