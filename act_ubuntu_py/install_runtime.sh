#!/usr/bin/env bash
# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export QAIHA_APP_ROOT="$SCRIPT_DIR"

source "$(dirname "${BASH_SOURCE[0]}")/scripts/python_utils.sh"
source "$(dirname "${BASH_SOURCE[0]}")/scripts/apt_utils.sh"
source "$(dirname "${BASH_SOURCE[0]}")/scripts/pip_utils.sh"
source "$(dirname "${BASH_SOURCE[0]}")/scripts/qairt_utils.sh"

install_python
install_qairt

$SUDO apt-add-repository -y ppa:ubuntu-qcom-iot/qcom-ppa
$SUDO apt-get update -q

# libegl1 + libgles2: MuJoCo renders headless through EGL.
# libegl-mesa0 + libgl1-mesa-dri: Mesa's EGL vendor and drivers (freedreno,
# llvmpipe), which provide the desktop OpenGL MuJoCo needs.
# qcom-fastrpc1: the FastRPC libraries the HTP needs inside the container.
install_apt_pkgs \
    libegl1 \
    libgles2 \
    libegl-mesa0 \
    libgl1-mesa-dri \
    qcom-fastrpc1

install_apt_pkg unzip

install_pip_deps -r "$SCRIPT_DIR/requirements.txt"

# The MuJoCo scene (XML + meshes, from the Apache-2.0 gym-aloha package).
SIM_ASSETS_URL="https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-apps/apps/act_ubuntu_py/act_sim_assets.zip"
SIM_ASSETS_SHA256="22a0c01c1a948c2282dc256f960987eda36f7a2463428a29192f494b3740439e"
sim_assets_zip="$(mktemp --suffix=.zip)"
with_retry "Download simulation assets" -- \
    download_and_verify "$SIM_ASSETS_URL" "$sim_assets_zip" "$SIM_ASSETS_SHA256"
unzip -q -o "$sim_assets_zip" -d "$SCRIPT_DIR/sim_assets"
rm -f "$sim_assets_zip"
