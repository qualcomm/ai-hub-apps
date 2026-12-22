#!/usr/bin/env bash
# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export QAIHA_APP_ROOT="$SCRIPT_DIR"

source "$(dirname "${BASH_SOURCE[0]}")/scripts/pip_utils.sh"
source "$(dirname "${BASH_SOURCE[0]}")/scripts/qairt_utils.sh"

RUN_LOG="$SCRIPT_DIR/test_run.log"

activate_venv

rm -f "$RUN_LOG"

# A cube at the centre of the placement area is a handover the policy completes.
python main.py \
    --qairt-path "$QAIRT_PATH" \
    --cube 0.1 0.5 \
    "$@" 2>&1 | tee "$RUN_LOG"

# The model must run on the NPU; fail if the app fell back to CPU.
if ! grep -qF "Using QNN HTP delegate for inference." "$RUN_LOG"; then
    echo "FAIL: model did not run on the NPU (CPU fallback detected)" >&2
    exit 1
fi
