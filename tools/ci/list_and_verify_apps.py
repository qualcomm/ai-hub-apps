#!/usr/bin/env python3
# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""Group CLI-registered apps by app_type, verify full coverage, and print results.

Prints one KEY=JSON_ARRAY line per app type (every AppType value) to stdout:
  ubuntu=["app_a", "app_b"]
  android=["app_c"]
  windows=[]
  imsdk=[]

Exits non-zero if any registry app is not covered by any group.

Apps and their app_type come from the registry of the qai-hub-apps CLI at --cli-python.

Usage:
  python list_and_verify_apps.py --cli-python qaiha-cli-test/bin/python
  python list_and_verify_apps.py --only chatapp_android,image_classification_android  # no coverage check
"""

import argparse
import json
import subprocess
import sys

from qai_hub_apps._internal.configs.info_yaml import AppType

parser = argparse.ArgumentParser()
parser.add_argument(
    "--only",
    default=set(),
    type=lambda s: {a.strip() for a in s.split(",") if a.strip()},
    help="Comma-separated app IDs to include (e.g. chatapp_android,image_classification_android). "
    "Omit to include all registered apps.",
)
parser.add_argument(
    "--cli-python",
    default=sys.executable,
    help="Python of the venv with the qai-hub-apps CLI to test (default: this one).",
)
args = parser.parse_args()

# -I keeps this script's dir off sys.path, so the CLI imports only from its own venv.
cli_out = subprocess.run(
    [
        args.cli_python,
        "-I",
        "-c",
        "import json; from qai_hub_apps import __version__; "
        "from qai_hub_apps.registry import Registry; "
        "print(json.dumps({'version': __version__, "
        "'apps': {a.id: a.app_type.value for a in Registry.load().apps}}))",
    ],
    check=True,
    stdout=subprocess.PIPE,
    text=True,
).stdout
cli = json.loads(cli_out.strip().splitlines()[-1])
print(f"qai-hub-apps CLI: {cli['version']} ({args.cli_python})", file=sys.stderr)

groups: dict[str, list[str]] = {t.value: [] for t in AppType}
all_apps = set()
for app_id, app_type in cli["apps"].items():
    all_apps.add(app_id)
    if args.only and app_id not in args.only:
        continue
    # An app_type unknown to this checkout is left out, so the coverage check flags it.
    if app_type in groups:
        groups[app_type].append(app_id)

if args.only:
    unknown = args.only - all_apps
    if unknown:
        print(f"ERROR: Unknown app IDs: {sorted(unknown)}", file=sys.stderr)
        sys.exit(1)
else:
    covered = {app_id for ids in groups.values() for app_id in ids}
    missing = all_apps - covered
    if missing:
        print(f"ERROR: Apps not covered by any group: {sorted(missing)}", file=sys.stderr)
        sys.exit(1)

counts = ", ".join(f"{key}={len(ids)}" for key, ids in groups.items())
print(
    f"Coverage OK: {sum(len(v) for v in groups.values())} apps {f'(filtered to: {sorted(args.only)}) ' if args.only else ''}— "
    f"{counts}",
    file=sys.stderr,
)

for key, ids in groups.items():
    print(f"{key}={json.dumps(ids)}")
