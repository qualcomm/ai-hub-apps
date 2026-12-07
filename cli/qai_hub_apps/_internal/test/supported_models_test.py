# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""Verify each app's supported model IDs against AI Hub Models metadata.

For each app it:

1. FAILS if any model ID in ``supported_models`` ``aihm_model_ids`` does not ship an asset matching
   the app's ``runtime`` + ``precisions`` + ``supported_devices``. Export-only
   models (no downloadable asset but exportable from source) always pass.
2. REPORTS — without failing — models that share the seed's use case and match
   the same filters but are not yet listed.
3. FAILS if an entry does not match the published ``metadata.json`` of the asset
   ``fetch`` downloads (the app's first runtime and precision): its
   ``component_key`` is missing, a bare model ID names a multi-component asset,
   or a supplementary file outside the asset root shares a folder with no model
   file.

The seed is the first model ID in ``supported_models`` (built and run
on-device by CI).
Apps with ``skip_supported_models_verify`` set are skipped.
Usage: ``pytest -m verify_supported_models``.
"""

from __future__ import annotations

from pathlib import PurePosixPath

import pytest
from packaging.version import Version
from qai_hub_models_cli.errors import AssetNotFoundError
from qai_hub_models_cli.proto.model_manifest_pb2 import ModelUseCase
from qai_hub_models_cli.proto.model_metadata_pb2 import ModelMetadata
from qai_hub_models_cli.proto_helpers.model_metadata import get_model_metadata
from qai_hub_models_cli.proto_helpers.model_release_assets import (
    filter_release_assets,
    get_model_release_assets,
)
from qai_hub_models_cli.proto_helpers.platform import get_platform
from qai_hub_models_cli.proto_helpers.release_manifest import (
    get_release_manifest,
    get_release_manifest_entry,
)
from qai_hub_models_cli.versions import CURRENT_VERSION

from qai_hub_apps._internal.configs.info_yaml import AppInfoInternal, AppStatus
from qai_hub_apps._internal.utils.paths import get_all_apps
from qai_hub_apps.configs.app_yaml import ComponentRef
from qai_hub_apps.configs.model_metadata import ModelMetadataError, model_components

pytestmark = pytest.mark.verify_supported_models


def _matches_app(
    model_id: str,
    version: Version,
    runtime: list[str] | None,
    precision: list[str] | None,
    devices: list[str] | None,
    skip_export_only: bool,
) -> bool:
    """Whether a model ships an asset matching the app's runtime/precision/devices.

    Export-only models (no downloadable asset but exportable from source) are skipped if *skip_export_only* = True
    """
    try:
        assets = get_model_release_assets(model_id, version=version)
    except AssetNotFoundError as e:
        return not skip_export_only and e.model_sharing_restricted
    except KeyError:
        return False
    try:
        filtered = filter_release_assets(
            assets,
            get_platform(version=version),
            runtime=runtime,
            precision=precision,
            device=devices,
        )
    except KeyError:
        return False
    return bool(filtered.assets)


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Parametrize ``app_info`` with every app that declares the fixture."""
    if "app_info" not in metafunc.fixturenames:
        return
    apps = [AppInfoInternal.from_app(p)[0] for p in get_all_apps()]
    metafunc.parametrize("app_info", apps, ids=[a.id for a in apps])


def test_supported_models(app_info: AppInfoInternal) -> None:
    if app_info.skip_supported_models_verify:
        pytest.skip(app_info.skip_supported_models_verify)
    if app_info.status == AppStatus.PUBLISHED_WEBSITE_ONLY:
        pytest.skip(
            "app is published_website_only; apps are not part of cli for automated verification"
        )

    version = (
        CURRENT_VERSION
        if app_info.qaihm_version is None
        else Version(app_info.qaihm_version)
    )

    runtime = [str(r) for r in app_info.runtime] or None
    precision = [str(p) for p in app_info.precisions] or None
    devices = [str(d.name) for d in app_info.supported_devices] or None
    listed = app_info.model_ids

    # Every listed model must match the app's runtime/precision/devices.
    # Export-only models are kept as-is (they remain valid app choices).
    invalid = [
        m
        for m in listed
        if not _matches_app(
            m, version, runtime, precision, devices, skip_export_only=False
        )
    ]

    # Report same-use-case models that match but are not listed.
    seed = listed[0]  # the first model ID is the one tested on-device
    listed_set = set(listed)
    try:
        seed_use_case = get_release_manifest_entry(seed, version=version).use_case
    except KeyError:
        seed_use_case = ModelUseCase.MODEL_USE_CASE_UNSPECIFIED

    suggestions: list[str] = []
    # use_case was added to the manifest in a later release; older versions leave
    # it UNSPECIFIED for every model, so skip suggestions when it isn't set.
    if seed_use_case != ModelUseCase.MODEL_USE_CASE_UNSPECIFIED:
        for entry in get_release_manifest(version).models:
            if entry.id in listed_set or entry.use_case != seed_use_case:
                continue
            # Skip export-only models when suggesting
            if _matches_app(
                entry.id, version, runtime, precision, devices, skip_export_only=True
            ):
                suggestions.append(entry.id)

    if suggestions:
        print(
            f"\n{app_info.id}: {len(suggestions)} unlisted model(s) match "
            f"runtime={runtime} precision={precision} devices={devices} "
            f"and share the seed's use case:\n  {', '.join(sorted(suggestions))}\n"
            "Consider adding them to supported_models if appropriate."
        )

    assert not invalid, (
        f"{app_info.id}: invalid supported_models entries with no AI Hub Models asset "
        f"matching the app's runtime={runtime}, precision={precision}, "
        f"supported_devices={devices}: {invalid}.\n"
        f"To fix, in apps/{app_info.id}/info.yaml remove each invalid entry, or "
        "replace it with a model that both matches this app's "
        "runtime/precision/device and has been verified to run with the app."
    )


def _fetched_metadata(
    model_id: str,
    version: Version,
    runtime: str,
    precision: str,
    devices: list[str] | None,
) -> ModelMetadata | None:
    """Metadata of the asset ``fetch`` downloads, or None if no asset is published."""
    try:
        assets = filter_release_assets(
            get_model_release_assets(model_id, version=version),
            get_platform(version=version),
            runtime=runtime,
            precision=precision,
            device=devices,
        ).assets
    except AssetNotFoundError:
        return None
    if not assets:
        return None
    asset = assets[0]
    return get_model_metadata(
        model_id,
        runtime=asset.runtime,
        precision=asset.precision,
        chipset=asset.chipset or None,
        version=version,
    )


def _component_errors(ref: ComponentRef, metadata: ModelMetadata) -> list[str]:
    """Why *ref* cannot be fetched from an asset with *metadata*."""
    try:
        components = model_components(metadata)
    except ModelMetadataError as e:
        return [str(e)]
    errors = []
    if ref.component_key is None and len(components) != 1:
        errors.append(
            f"bare '{ref}' names an asset with components {sorted(components)}; "
            "add the component key"
        )
    elif ref.component_key is not None and ref.component_key not in components:
        errors.append(f"no component '{ref.component_key}' in {sorted(components)}")
    folders = {PurePosixPath(f.filename).parent for f in metadata.model_files}
    folders.add(PurePosixPath("."))  # root files belong to every component
    orphans = [
        f.filename
        for f in metadata.supplementary_files
        if PurePosixPath(f.filename).parent not in folders
    ]
    if orphans:
        errors.append(f"supplementary files in no model file's folder: {orphans}")
    return errors


def test_supported_model_components(app_info: AppInfoInternal) -> None:
    if app_info.skip_supported_models_verify:
        pytest.skip(app_info.skip_supported_models_verify)
    if app_info.status == AppStatus.PUBLISHED_WEBSITE_ONLY:
        pytest.skip("app is published_website_only; it is not fetched by the CLI")
    if app_info.disable_cli_model_fetch:
        pytest.skip("app fetches its models at runtime")

    version = (
        CURRENT_VERSION
        if app_info.qaihm_version is None
        else Version(app_info.qaihm_version)
    )
    runtime = str(app_info.runtime[0])
    precision = str(app_info.precisions[0])
    devices = [str(d.name) for d in app_info.supported_devices] or None

    metadata: dict[str, ModelMetadata | None] = {}
    errors = []
    for component, refs in app_info.supported_models.models.items():
        for ref in refs:
            if ref.model_id not in metadata:
                metadata[ref.model_id] = _fetched_metadata(
                    ref.model_id, version, runtime, precision, devices
                )
            meta = metadata[ref.model_id]
            if (
                meta is None
            ):  # export-only, or no asset (reported by test_supported_models)
                continue
            errors += [f"{component}: {ref}: {e}" for e in _component_errors(ref, meta)]

    assert not errors, (
        f"{app_info.id}: supported_models entries do not match the AI Hub Models "
        f"{version} assets (runtime={runtime}, precision={precision}):\n  "
        + "\n  ".join(errors)
        + f"\nFix apps/{app_info.id}/info.yaml, or report the asset's metadata.json "
        "to the AI Hub Models maintainers."
    )
