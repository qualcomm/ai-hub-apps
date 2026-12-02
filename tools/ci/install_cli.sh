# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
#
# Installs the qai-hub-apps CLI from one of several sources:
#   source  -> editable install from the checked-out repo (cli/); no version needed
#   s3      -> published wheel from the self-hosted dev wheel index
#   staging -> published wheel from test.pypi.org
#   prod    -> published wheel from pypi.org
#
# Published installs pin the version (--version), pass --pre (no-op for finals,
# required for dev/rc pins), resolve transitive deps from real PyPI, and retry.
#
# With --venv, installs into that venv's python; otherwise
# installs into the active environment.
#
# With --wheel-dir, also leaves the installed version's wheel in that directory:
# published sources download it and install from it; source builds it from cli/.
#
# With --extras (e.g. dev), also installs those optional dependency groups.
#
# Usage:
#   install_cli.sh --source source [--venv <path>] [--wheel-dir <dir>] [--extras <extras>]
#   install_cli.sh --source {s3|staging|prod} --version <version> [--venv <path>] [--wheel-dir <dir>] [--extras <extras>]
# ---------------------------------------------------------------------

set -euo pipefail

# shellcheck source=tools/ci/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

SOURCE=""
VERSION=""
VENV=""
WHEEL_DIR=""
EXTRAS=""

while [ $# -gt 0 ]; do
    case $1 in
        --source) SOURCE="$2"; shift ;;
        --source=*) SOURCE="${1#--source=}" ;;
        --version) VERSION="$2"; shift ;;
        --version=*) VERSION="${1#--version=}" ;;
        --venv) VENV="$2"; shift ;;
        --venv=*) VENV="${1#--venv=}" ;;
        --wheel-dir) WHEEL_DIR="$2"; shift ;;
        --wheel-dir=*) WHEEL_DIR="${1#--wheel-dir=}" ;;
        --extras) EXTRAS="$2"; shift ;;
        --extras=*) EXTRAS="${1#--extras=}" ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
    shift
done

# Tool-specific extra args (e.g. trusting a plain-HTTP index); set per source below.
PIP_EXTRA_ARGS=()
UV_EXTRA_ARGS=()

# Install into a specific venv's python when --venv is given, else the active env.
pip_install() {
    UV_AVAILABLE=$(command -v uv >/dev/null 2>&1 && echo true || echo false)
    if [ -n "$VENV" ]; then
        if [ "$UV_AVAILABLE" = true ]; then
            uv pip install --no-cache --python "$VENV/bin/python" "${UV_EXTRA_ARGS[@]}" "$@"
        else
            "$VENV/bin/pip" install --no-cache-dir "${PIP_EXTRA_ARGS[@]}" "$@"
        fi
    else
        if [ "$UV_AVAILABLE" = true ]; then
            uv pip install --no-cache "${UV_EXTRA_ARGS[@]}" "$@"
        else
            pip install --no-cache-dir "${PIP_EXTRA_ARGS[@]}" "$@"
        fi
    fi
}

EXTRAS_SUFFIX=""
[ -n "$EXTRAS" ] && EXTRAS_SUFFIX="[$EXTRAS]"

PYTHON="python"
[ -n "$VENV" ] && PYTHON="$VENV/bin/python"

if [ -n "$WHEEL_DIR" ]; then
    mkdir -p "$WHEEL_DIR"
    WHEEL_DIR="$(cd "$WHEEL_DIR" && pwd)"
    rm -f "$WHEEL_DIR"/qai_hub_apps-*.whl
fi

if [ "$SOURCE" = "source" ]; then
    if [ -n "$WHEEL_DIR" ]; then
        echo "Building qai-hub-apps wheel from cli/ into $WHEEL_DIR"
        (cd "$(repo_root)" && "$PYTHON" tools/ci/build_cli_wheel.py "$WHEEL_DIR")
    fi
    echo "Installing qai-hub-apps (editable) from cli/"
    pip_install -e "$(repo_root)/cli/$EXTRAS_SUFFIX"
    exit 0
fi

case "$SOURCE" in
    s3)
        HOST="qaihub-public-python-wheels.s3-website-us-west-2.amazonaws.com"
        INDEX_URL="http://$HOST/"
        # pip/uv ignore a plain-HTTP index unless the host is explicitly trusted.
        PIP_EXTRA_ARGS=(--trusted-host "$HOST")
        # --index-strategy: uv otherwise locks qai-hub-apps to the pypi --extra-index-url.
        UV_EXTRA_ARGS=(--allow-insecure-host "$HOST" --index-strategy unsafe-best-match)
        ;;
    staging)
        INDEX_URL="https://test.pypi.org/simple/"
        UV_EXTRA_ARGS=(--index-strategy unsafe-best-match)
        ;;
    prod)    INDEX_URL="https://pypi.org/simple/" ;;
    *) echo "ERROR: --source must be 'source', 's3', 'staging', or 'prod', got '$SOURCE'"; exit 1 ;;
esac

[ -n "$VERSION" ] || { echo "ERROR: --version is required for source '$SOURCE'"; exit 1; }

V="${VERSION#v}"
echo "Installing qai-hub-apps==$V from $SOURCE ($INDEX_URL)"
# Download the wheel with pip (uv has no download command), then install that exact
# file; its dependencies resolve from PyPI.
install_published() {
    if [ -z "$WHEEL_DIR" ]; then
        pip_install \
            --pre \
            --index-url "$INDEX_URL" \
            --extra-index-url "https://pypi.org/simple/" \
            "qai-hub-apps$EXTRAS_SUFFIX==$V"
        return
    fi
    "$PYTHON" -m pip download \
        --no-cache-dir \
        --no-deps \
        --only-binary=:all: \
        --pre \
        --index-url "$INDEX_URL" \
        "${PIP_EXTRA_ARGS[@]}" \
        --dest "$WHEEL_DIR" \
        "qai-hub-apps==$V" || return
    local wheels=("$WHEEL_DIR"/qai_hub_apps-*.whl)
    pip_install "${wheels[0]}$EXTRAS_SUFFIX"
}

for i in {1..10}; do
    install_published && break
    echo "Attempt $i failed, retrying in 60s..."
    sleep 60
    if [ "$i" -eq 10 ]; then
        echo "ERROR: Failed to install qai-hub-apps==$V after 10 attempts"
        exit 1
    fi
done
