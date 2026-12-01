# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

import dataclasses
import functools
import logging
import os
import shutil
import tempfile
import zipfile
from collections.abc import Callable, ValuesView
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, NamedTuple

from packaging.version import Version
from prettytable import PrettyTable
from qai_hub_models_cli.fetch import get_asset_url
from qai_hub_models_cli.proto.model_metadata_pb2 import (
    ModelFileMetadata,
    ModelMetadata,
)
from qai_hub_models_cli.proto_helpers.release_assets import AssetNotFoundError
from qai_hub_models_cli.utils import (
    download,
    extract_zip_file,
    get_next_free_path,
    wrap_table_column,
)
from qai_hub_models_cli.versions import CURRENT_VERSION as QAIHM_VERSION

from qai_hub_apps import __version__, _is_dev
from qai_hub_apps.configs.app_yaml import (
    AppInfo,
    AppLanguage,
    AppStatus,
    ComponentRef,
)
from qai_hub_apps.configs.manifest import Manifest, ModelProvenance
from qai_hub_apps.configs.model_asset import (
    ComponentSelection,
    ModelAsset,
    ModelRequest,
)
from qai_hub_apps.configs.model_metadata import (
    METADATA_FILENAME,
    ModelMetadataError,
    load_model_metadata,
    model_components,
    supplementary_files_for,
    unlisted_files,
    write_model_metadata,
)
from qai_hub_apps.configs.registry_yaml import AppRegistry
from qai_hub_apps.errors import (
    AppIncompatibleError,
    AppNotFoundError,
    InvalidArgumentError,
    ModelAssetNotFoundError,
    QAIHubAppsError,
)
from qai_hub_apps.logging_utils import is_quiet
from qai_hub_apps.registry.remote import ensure_registry
from qai_hub_apps.utils.devices import is_aot_runtime
from qai_hub_apps.utils.github import make_issue_url
from qai_hub_apps.utils.scripts import confirm
from qai_hub_apps.validate import is_app_supported

# _internal is dev-only tooling, absent from released wheels.
_bundle_app: Callable[..., None] | None
try:
    from qai_hub_apps._internal.bundlers import bundle_app as _bundle_app
except ImportError:  # pragma: no cover
    _bundle_app = None

if TYPE_CHECKING:
    from qai_hub_apps.registry.filters import AppFilter

logger = logging.getLogger(__name__)

DEFAULT_DEPRECATION_MESSAGE = (
    "This app is deprecated and may be removed in a future release."
)


class _StagedComponent(NamedTuple):
    """A selection whose asset is staged, with the asset component it uses."""

    selection: ComponentSelection
    asset_dir: Path
    metadata: ModelMetadata
    key: str


class App:
    """CLI-layer wrapper around AppInfo. Owns presentation logic."""

    def __init__(self, info: AppInfo) -> None:
        self._info = info

    def __getattr__(self, name: str) -> Any:
        # Transparently delegate field access to the underlying AppInfo.
        return getattr(self._info, name)

    def deprecation_message(self) -> str | None:
        """Return the deprecation message for this app, or None if not deprecated.

        Uses the app's ``deprecation_notice`` when set, otherwise a default message.
        """
        if self.status != AppStatus.DEPRECATED:
            return None
        return self.deprecation_notice or DEFAULT_DEPRECATION_MESSAGE

    def _ensure_model_supported(self, model_asset: ModelAsset) -> None:
        """Raise if the model asset is unsupported by the app."""
        model_id = model_asset.model_id
        assert model_id is not None
        logger.debug(
            "Checking model '%s' against supported models %s for app '%s'",
            model_id,
            self.model_ids,
            self.id,
        )
        if model_id not in self.model_ids:
            available = ", ".join(self.model_ids) or "none"
            raise AppIncompatibleError(
                f"Model '{model_id}' is not supported for this app. Supported models: {available}"
            )
        if model_asset.chipset is not None:
            self._ensure_chipset_supported(model_asset.chipset)
        if model_asset.device is not None:
            self._ensure_device_supported(model_asset.device)

    def _ensure_device_supported(self, device: str) -> None:
        """Raise if *device* is not one of the app's supported devices.

        No-op when the app declares no ``supported_devices``.
        """
        if not self.supported_devices:
            return
        logger.debug(
            "Checking device '%s' against supported devices %s for app '%s'",
            device,
            self.supported_devices,
            self.id,
        )
        if device not in self.supported_devices:
            available = ", ".join(self.supported_devices)
            raise AppIncompatibleError(
                f"Device '{device}' is not supported for this app. "
                f"Supported devices: {available}"
            )

    @functools.cached_property
    def supported_chipsets(self) -> frozenset[str]:
        """The chipsets of the app's ``supported_devices``, resolved and cached."""
        return frozenset(d.chipset for d in self.supported_devices)

    def _ensure_chipset_supported(self, chipset: str) -> None:
        """Raise if *chipset* is not one of the app's supported chipsets.

        No-op when the app declares no ``supported_devices``.
        """
        if not self.supported_chipsets:
            return
        logger.debug(
            "Checking chipset '%s' against supported chipsets %s for app '%s'",
            chipset,
            self.supported_chipsets,
            self.id,
        )
        if chipset not in self.supported_chipsets:
            available = ", ".join(sorted(self.supported_chipsets))
            raise AppIncompatibleError(
                f"Chipset '{chipset}' is not supported for this app. "
                f"Supported chipsets: {available}"
            )

    def _stage_app(self, tmp: Path) -> Path:
        """Stage the app source into *tmp* and return the staged directory.

        Uses the registry source URL when present; otherwise (dev install only)
        bundles the app from local source.
        """
        staged = tmp / self.id
        logger.debug("Staging app '%s' into %s", self.id, staged)
        if self.url is not None:
            logger.info("Fetching from: %s", self.url.source)
            result = download(self.url.source, staged, extract=True, quiet=is_quiet())
            logger.debug("Downloaded and extracted app source to %s", result)
            return result
        logger.debug("No source URL in registry for '%s'", self.id)
        if not _is_dev():
            raise QAIHubAppsError(
                "No source URL found in registry. "
                "The registry may be outdated. Please upgrade: pip install -U qai-hub-apps"
            )
        # Dev install + no URL: bundle from source on-the-fly.
        if _bundle_app is None:
            raise QAIHubAppsError(
                "Dev install detected but qai_hub_apps._internal is not available. "
                "Install it with: pip install -e 'cli/[dev]'"
            )
        logger.debug("Dev install: bundling '%s' from source...", self.id)
        # bundle_app with make_zip=False writes to tmp/<app_id>/ == staged
        _bundle_app(self.id, tmp, make_zip=False)
        logger.debug("Bundled '%s' from source into %s", self.id, staged)
        return staged

    def _stage_model(self, model_asset: ModelAsset, dest: Path) -> None:
        """Stage the model asset into *dest*.

        Copies/extracts a locally-exported model (directory or .zip), or
        resolves and downloads the model asset.
        """
        if model_asset.path is not None:
            src = model_asset.path
            logger.debug("Staging local model from %s into %s", src, dest)
            if zipfile.is_zipfile(src):
                logger.debug("Local model is a zip; extracting %s", src)
                extract_zip_file(src, dest)
            elif src.is_dir():
                logger.debug("Local model is a directory; copying %s", src)
                shutil.copytree(src, dest)
            else:
                raise AppIncompatibleError(
                    f"--model path must be a directory or a .zip file: {src}"
                )
            return

        assert model_asset.model_id is not None  # set when path is None
        try:
            resolved_qaihm_version = (
                Version(self.qaihm_version) if self.qaihm_version else QAIHM_VERSION
            )
            logger.debug(
                "Resolving asset URL: model=%s runtime=%s precision=%s version=%s "
                "chipset=%s device=%s",
                model_asset.model_id,
                self.runtime[0],
                self.precisions[0],
                resolved_qaihm_version,
                model_asset.chipset,
                model_asset.device,
            )
            model_download_url = get_asset_url(
                model=model_asset.model_id,
                runtime=self.runtime[0],
                precision=self.precisions[0],
                version=resolved_qaihm_version,
                chipset=model_asset.chipset,
                device=model_asset.device,
                quiet=True,
            )
        except AssetNotFoundError as e:
            reason = str(e)
            if e.model_sharing_restricted:
                reason += (
                    " After exporting, point to the assets when fetching the app:\n"
                    f"  qai-hub-apps fetch {self.id} --model <exported_model_path>"
                )
            else:
                reason += (
                    f" Check what the app supports:\n  qai-hub-apps info {self.id}"
                )
            raise ModelAssetNotFoundError(
                model_asset.model_id,
                model_asset.chipset or model_asset.device,
                reason=reason,
            ) from e
        except KeyError as e:
            raise ModelAssetNotFoundError(
                model_asset.model_id, model_asset.chipset or model_asset.device
            ) from e
        logger.info("Fetching model from: %s", model_download_url)
        download(model_download_url, dest, extract=True, quiet=is_quiet())
        logger.debug("Downloaded and extracted model asset into %s", dest)

    def _read_model_metadata(
        self, model_dir: Path, model_asset: ModelAsset
    ) -> ModelMetadata:
        """Read and validate metadata.json for a model in *model_dir*."""
        is_local = model_asset.path is not None
        metadata_path = model_dir / METADATA_FILENAME
        logger.debug("Reading model metadata from %s", metadata_path)
        if not metadata_path.exists():
            if is_local:
                raise AppIncompatibleError(
                    f"No metadata.json found in '{model_asset.path}'. Point --model at "
                    "the exported model directory (or .zip) that contains metadata.json. "
                    "Ensure you exported the model using the AI Hub Models package "
                    "(https://github.com/qualcomm/ai-hub-models)."
                )
            issue_url = make_issue_url(
                title=f"Model asset missing metadata.json for app '{self.id}'",
                body=(f"App: {self.id}\nModel ID: {model_asset.model_id}"),
            )
            raise AppIncompatibleError(
                f"The model '{model_asset.model_id}' downloaded for '{self.id}' is missing metadata.json. "
                f"This is likely a bug - please file an issue and we'll look into it:\n"
                f"  {issue_url}"
            )
        try:
            metadata = load_model_metadata(metadata_path)
        except ModelMetadataError as e:
            reason = str(e)
        else:
            missing = [
                name
                for name, present in (
                    ("model_id", bool(metadata.model_id)),
                    ("model_files", bool(metadata.model_files)),
                )
                if not present
            ]
            if not missing:
                logger.debug(
                    "Parsed metadata: model_id=%s, model_files=%s",
                    metadata.model_id,
                    [f.filename for f in metadata.model_files],
                )
                return metadata
            reason = f"missing required field(s): {', '.join(missing)}"

        if is_local:
            raise AppIncompatibleError(
                f"metadata.json at '{model_asset.path}' is invalid: {reason}. "
                "Ensure you exported the model using the AI Hub Models package "
                "(https://github.com/qualcomm/ai-hub-models)."
            )
        issue_url = make_issue_url(
            title=f"Invalid model asset metadata for app '{self.id}'",
            body=(
                f"App: {self.id}\nModel ID: {model_asset.model_id}\n"
                f"AI Hub Models version: {QAIHM_VERSION}\n"
                f"Error: {reason}"
            ),
        )
        raise AppIncompatibleError(
            f"metadata.json for model '{model_asset.model_id}' downloaded for '{self.id}' "
            f"is invalid: {reason}. "
            f"This is likely a bug - please file an issue and we'll look into it:\n"
            f"  {issue_url}"
        )

    def _place_models_in_app(
        self, app_dir: Path, staged: list[_StagedComponent]
    ) -> None:
        """Place each staged component's model and supplementary files into the app.

        A component's model file is renamed to its ``supported_models``
        destination. Its supplementary files go to their
        ``supported_models.supplementary_files`` destination, or else next to
        the model under their own names, so a file at the asset root lands next
        to every component. A single-component app gets one ``metadata.json``;
        otherwise each component gets ``<component>_metadata.json``.

        Parameters
        ----------
        app_dir
            The app directory to place the files into.
        staged
            The staged components, one per app component.

        Raises
        ------
        AppIncompatibleError
            If two different files would be placed at the same path.
        """
        # Plan every placement before touching the app, so a clash raises with
        # the app unchanged. Destination (relative to app_dir) -> source file.
        sources: dict[Path, Path] = {}
        moves: list[tuple[Path, Path]] = []
        metadata_out: list[tuple[ModelMetadata, Path]] = []
        provenance: list[ModelProvenance] = []
        single = len(self.supported_models.paths) == 1

        # Two components may place the same source file at one destination,
        # but not two different files.
        def claim(src: Path, dst: Path, comp: _StagedComponent) -> None:
            existing = sources.get(dst)
            if existing is None:
                sources[dst] = src
                moves.append((src, dst))
            elif existing != src:
                raise AppIncompatibleError(
                    f"Component '{comp.selection.component}' ({comp.metadata.model_id}) "
                    f"would place '{dst.as_posix()}', which another selected "
                    "component already provides. Choose components whose "
                    "files do not share names."
                )

        for comp in staged:
            sel = comp.selection
            dst_model = Path(self.supported_models.paths[sel.component])
            dst_dir = dst_model.parent
            # The component's model file, renamed to its dst_path.
            model_file = model_components(comp.metadata)[comp.key]
            claim(comp.asset_dir / model_file.filename, dst_model, comp)
            # Its supplementary files, at their supplementary_files destination or
            # next to the model file. Asset path -> where it is placed.
            placed_supplementary = {
                name: self._supplementary_destination(name, dst_dir)
                for name in supplementary_files_for(comp.metadata, comp.key)
            }
            for name, dst in placed_supplementary.items():
                claim(comp.asset_dir / name, dst, comp)

            # Its metadata.json, trimmed to the files placed for it.
            meta_name = (
                METADATA_FILENAME if single else f"{sel.component}_{METADATA_FILENAME}"
            )
            meta_dst = dst_dir / meta_name
            if meta_dst in sources:
                raise AppIncompatibleError(
                    f"Component '{sel.component}' metadata would overwrite "
                    f"'{meta_dst.as_posix()}'."
                )
            sources[meta_dst] = comp.asset_dir / METADATA_FILENAME
            placed_meta = self._component_metadata(
                comp.metadata, model_file, dst_model.name, placed_supplementary, dst_dir
            )
            # What was placed, so a later switch can remove exactly these files.
            provenance.append(
                ModelProvenance(
                    model_id=comp.metadata.model_id,
                    component=sel.component,
                    component_key=comp.key,
                    requested=sel.asset,
                    files=[
                        dst_model.as_posix(),
                        *(dst.as_posix() for dst in placed_supplementary.values()),
                        meta_dst.as_posix(),
                    ],
                )
            )
            metadata_out.append((placed_meta, meta_dst))

        # Apply the plan: remove the previous model's files, move the new ones
        # in, write their metadata and record them in the manifest.
        self._remove_recorded_model_files(app_dir)
        # A file shared by components placed in different folders is moved once,
        # then copied from there.
        placed: dict[Path, Path] = {}
        for src, dst in moves:
            logger.debug("Placing %s -> %s", src, dst)
            (app_dir / dst).parent.mkdir(parents=True, exist_ok=True)
            if src in placed:
                shutil.copy2(app_dir / placed[src], app_dir / dst)
            else:
                shutil.move(str(src), app_dir / dst)
                placed[src] = dst
        for placed_meta, meta_dst in metadata_out:
            write_model_metadata(placed_meta, app_dir / meta_dst)

        manifest = Manifest.load(app_dir, self.id)
        manifest.models = provenance
        manifest.write(app_dir)

    def _supplementary_destination(self, name: str, model_dir: Path) -> Path:
        """Where supplementary file *name* (its path in the asset) is placed.

        Its ``supported_models.supplementary_files`` destination if one is set
        for the file name, else next to the model in *model_dir*.
        """
        file_name = PurePosixPath(name).name
        override = self.supported_models.supplementary_paths.get(file_name)
        return Path(override) if override else model_dir / file_name

    @staticmethod
    def _component_metadata(
        metadata: ModelMetadata,
        model_file: ModelFileMetadata,
        placed_name: str,
        supplementary: dict[str, Path],
        meta_dir: Path,
    ) -> ModelMetadata:
        """Metadata for one placed component, with file paths as placed in the app.

        Supplementary files are listed relative to *meta_dir*, the directory
        the metadata is written to.
        """
        out = ModelMetadata()
        out.CopyFrom(metadata)
        # Keep only this component's model file, under its placed name.
        del out.model_files[:]
        placed_file = out.model_files.add()
        placed_file.CopyFrom(model_file)
        placed_file.filename = placed_name
        # Keep only its supplementary files, at their placed paths relative to
        # meta_dir.
        kept = [f for f in metadata.supplementary_files if f.filename in supplementary]
        del out.supplementary_files[:]
        for f in kept:
            entry = out.supplementary_files.add()
            entry.CopyFrom(f)
            entry.filename = Path(
                os.path.relpath(supplementary[f.filename], meta_dir)
            ).as_posix()
        return out

    def bundled_models(self, app_dir: Path) -> list[ModelProvenance]:
        """Return the models recorded in *app_dir* (empty if none is recorded)."""
        return Manifest.load(app_dir, self.id).models

    def bundles(self, app_dir: Path, model_request: ModelRequest) -> bool:
        """Whether the models recorded in *app_dir* were fetched for *model_request*.

        False when nothing is recorded, so an app with no model counts as not
        bundling the requested one. The requested chipset/device only counts for
        an ahead-of-time compiled runtime, whose assets are chipset-specific;
        for any other runtime it does not select the asset, so a request that
        names a different target still bundles the same model.
        """
        recorded = {
            b.component: (b.component_key, b.requested)
            for b in self.bundled_models(app_dir)
            if b.requested is not None
        }
        if not recorded:
            return False
        try:
            selections = self.resolve_model_request(model_request)
        except QAIHubAppsError:
            return False
        aot = is_aot_runtime(self.runtime[0])

        def target(asset: ModelAsset) -> tuple:
            chipset = asset.resolved_chipset() if aot else None
            return (asset.model_id, asset.path, chipset)

        if set(recorded) != {sel.component for sel in selections}:
            return False
        for sel in selections:
            key, requested = recorded[sel.component]
            if sel.component_key not in (None, key):
                return False
            if target(requested) != target(sel.asset):
                return False
        return True

    def _remove_recorded_model_files(self, app_dir: Path) -> None:
        """Delete the model files a previous placement recorded in the manifest."""
        for previous in Manifest.load(app_dir, self.id).models:
            logger.debug("Removing previously placed model files: %s", previous.files)
            for name in previous.files:
                stale = app_dir / name
                if stale.is_dir():
                    shutil.rmtree(stale)
                elif stale.exists():
                    stale.unlink()

    def _to_asset(
        self, entry: str, kind: str, model_request: ModelRequest
    ) -> ModelAsset:
        """Build the ModelAsset one request entry names (a model ID or a local path)."""
        if kind == "path":
            return ModelAsset(path=Path(entry).resolve())
        if kind == "auto" and Path(entry).exists():
            if model_request.chipset is not None or model_request.device is not None:
                flag = "--device" if model_request.device is not None else "--chipset"
                logger.warning("%s is ignored when --model is a local path.", flag)
            return ModelAsset(path=Path(entry))
        return ModelAsset(
            model_id=entry.partition(":")[0],
            chipset=model_request.chipset,
            device=model_request.device,
        )

    def _match_component(
        self, component: str, model_id: str, component_key: str | None, entry: str
    ) -> ComponentRef:
        """Return the one ``supported_models`` entry of *component* that matches.

        Parameters
        ----------
        component
            The app component.
        model_id
            The requested model ID.
        component_key
            The requested model component, or None for any.
        entry
            The request entry, for error messages.

        Returns
        -------
        ComponentRef
            The matching entry.

        Raises
        ------
        AppIncompatibleError
            If the model is not supported or nothing matches.
        InvalidArgumentError
            If more than one entry matches.
        """
        if model_id not in self.model_ids:
            available = ", ".join(self.model_ids) or "none"
            raise AppIncompatibleError(
                f"Model '{model_id}' is not supported for this app. Supported models: {available}"
            )
        accepted = self.supported_models.models[component]
        matches = [
            ref
            for ref in accepted
            if ref.model_id == model_id
            and (component_key is None or ref.component_key == component_key)
        ]
        if not matches:
            listed = ", ".join(str(r) for r in accepted)
            raise AppIncompatibleError(
                f"'{entry}' is not supported for component '{component}' of this app. "
                f"Supported for '{component}': {listed}"
            )
        if len(matches) > 1:
            options = ", ".join(f"{component}:{r}" for r in matches)
            raise InvalidArgumentError(
                f"'{entry}' matches several components of '{model_id}' for "
                f"'{component}'. Pick one with --model {options}"
            )
        return matches[0]

    def resolve_model_request(
        self, model_request: ModelRequest
    ) -> list[ComponentSelection]:
        """Resolve *model_request* to one selection per model the app needs.

        Local paths are matched against ``supported_models`` once their
        metadata is read.

        Parameters
        ----------
        model_request
            The user's request.

        Returns
        -------
        list[ComponentSelection]
            The selections, in ``supported_models`` order.

        Raises
        ------
        InvalidArgumentError
            If the request is malformed, names a component twice, or leaves
            one out.
        """
        # Map each app component to its entry: ``component:entry,...``, or a
        # single entry used for every component.
        model_arg = model_request.model_arg.strip()
        components = list(self.supported_models.paths)
        entries = [e.strip() for e in model_arg.split(",")]
        per_component: dict[str, str] = {}
        for entry in entries:
            head, sep, rest = entry.partition(":")
            if sep and head in components:
                if head in per_component:
                    raise InvalidArgumentError(
                        f"Component '{head}' is given more than once in '{model_arg}'."
                    )
                per_component[head] = rest.strip()
            elif len(entries) == 1:
                per_component = dict.fromkeys(components, entry)
            else:
                raise InvalidArgumentError(
                    f"'{entry}' does not name a component of '{self.id}'. Use "
                    f"<component>:<model> for each of: {', '.join(components)}"
                )
        missing = [c for c in components if c not in per_component]
        if missing:
            raise InvalidArgumentError(
                f"No model given for component(s) {', '.join(missing)} of "
                f"'{self.id}'. Name a model for every component, e.g. "
                f"--model {','.join(f'{c}:<model>' for c in components)}"
            )

        # Turn each entry into an asset. A model ID must be listed for its
        # component; a local path is matched once staged (_check_component).
        selections = []
        for component in components:
            entry = per_component[component]
            asset = self._to_asset(entry, model_request.kind, model_request)
            component_key = None
            if asset.model_id is not None:
                model_id, _, key = entry.partition(":")
                ref = self._match_component(component, model_id, key or None, entry)
                component_key = ref.component_key
            selections.append(
                ComponentSelection(
                    component=component, asset=asset, component_key=component_key
                )
            )
        return selections

    def default_model_request(self, device: str | None = None) -> ModelRequest | None:
        """Request each component's first listed model, or None for runtime-fetch apps."""
        if self.disable_cli_model_fetch:
            return None
        return ModelRequest(
            model_arg=self.supported_models.default_model_arg(),
            kind="id",
            device=device,
        )

    def _validate_model_request(
        self, model_request: ModelRequest, no_model_hint: str
    ) -> list[ComponentSelection]:
        """Resolve *model_request*, raising if it cannot be bundled into this app."""
        if self.disable_cli_model_fetch:
            raise AppIncompatibleError(
                f"App '{self.id}' downloads its model at runtime and bundles no model files. "
                f"{no_model_hint}"
            )

        selections = self.resolve_model_request(model_request)
        for sel in selections:
            asset = sel.asset
            # An auto-resolved `--model` whose value is both a supported model
            # and an existing path is ambiguous.
            if asset.path is not None:
                if str(asset.path) in self.model_ids:
                    raise InvalidArgumentError(
                        f"'{asset.path}' is both a supported model id and a local path. "
                        "Use --model-id or --model-path to disambiguate."
                    )
                continue
            self._ensure_model_supported(asset)
        return selections

    def _check_component(
        self, sel: ComponentSelection, metadata: ModelMetadata
    ) -> ComponentSelection:
        """Return *sel* with the component of *metadata* it uses filled in.

        Parameters
        ----------
        sel
            The selection to check.
        metadata
            Metadata of the staged asset *sel* names.

        Returns
        -------
        ComponentSelection
            *sel*, with ``component_key`` set for a local export.

        Raises
        ------
        AppIncompatibleError
            If the asset lacks the selected component, a bare reference points
            at a multi-component asset, or a local export's model is not
            supported for the component.
        """
        try:
            components = model_components(metadata)
        except ModelMetadataError as e:
            raise AppIncompatibleError(str(e)) from e
        # A local export's model ID is only known from its metadata.
        if sel.asset.path is not None:
            ref = self._match_component(
                sel.component, metadata.model_id, None, str(sel.asset.path)
            )
            sel = dataclasses.replace(sel, component_key=ref.component_key)
        # With no component named, the asset must have exactly one.
        key = sel.component_key
        if key is None:
            if len(components) != 1:
                raise AppIncompatibleError(
                    f"Model '{metadata.model_id}' has several components "
                    f"({', '.join(components)}); this app expects one. "
                    "List the component in supported_models as "
                    f"'{metadata.model_id}:<component>'."
                )
        elif key not in components:
            raise AppIncompatibleError(
                f"Model '{metadata.model_id}' has no component '{key}'. "
                f"Available components: {', '.join(components)}"
            )
        return sel

    def _stage_and_validate_models(
        self, selections: list[ComponentSelection], tmp: Path
    ) -> list[_StagedComponent]:
        """Stage each distinct asset in *selections* under *tmp* and validate it."""
        staged_assets: dict[ModelAsset, tuple[Path, ModelMetadata]] = {}
        result = []
        for sel in selections:
            # Components that share an asset download it once.
            if sel.asset not in staged_assets:
                model_tmp = tmp / f"model_asset_{len(staged_assets)}"
                staged_assets[sel.asset] = self._stage_and_validate_model(
                    sel.asset, model_tmp
                )
            model_dir, metadata = staged_assets[sel.asset]
            sel = self._check_component(sel, metadata)
            # The asset component to place: the named one, or its only one.
            key = sel.component_key or next(iter(model_components(metadata)))
            result.append(_StagedComponent(sel, model_dir, metadata, key))
        return result

    def _stage_and_validate_model(
        self, model_asset: ModelAsset, model_tmp: Path
    ) -> tuple[Path, ModelMetadata]:
        """Stage *model_asset* into *model_tmp* and validate it against this app."""
        self._stage_model(model_asset, model_tmp)
        metadata = self._read_model_metadata(model_tmp, model_asset)
        logger.debug("Validating staged model against app '%s'", self.id)
        meta_model_id = metadata.model_id
        if model_asset.path is not None:
            # check the local model is supported by the app
            self._ensure_model_supported(ModelAsset(model_id=meta_model_id))
        elif meta_model_id != model_asset.model_id:
            # the downloaded asset's model should match the requested one
            issue_url = make_issue_url(
                title=f"Model asset id mismatch for app '{self.id}'",
                body=(
                    f"App: {self.id}\n"
                    f"Requested model ID: {model_asset.model_id}\n"
                    f"metadata.json model ID: {meta_model_id}\n"
                    f"AI Hub Models version: {QAIHM_VERSION}"
                ),
            )
            raise AppIncompatibleError(
                f"The downloaded model asset for '{self.id}' reports model id "
                f"'{meta_model_id}', but '{model_asset.model_id}' was requested. "
                f"This is likely a bug - please file an issue and we'll look into it:\n"
                f"  {issue_url}"
            )
        unlisted = unlisted_files(metadata, model_tmp)
        if unlisted:
            source = (
                model_asset.path or f"'{meta_model_id}' (AI Hub Models {QAIHM_VERSION})"
            )
            raise AppIncompatibleError(
                f"The model asset {source} contains files its metadata.json does "
                f"not list: {', '.join(unlisted)}. Every file in a model asset "
                "must be listed in its metadata.json."
            )
        return model_tmp, metadata

    def _bundle_models(
        self, selections: list[ComponentSelection], tmp: Path, app_dir: Path
    ) -> list[str]:
        """Stage *selections* under *tmp* and place them into *app_dir*.

        Returns the model IDs placed.
        """
        staged = self._stage_and_validate_models(selections, tmp)
        self._place_models_in_app(app_dir, staged)
        return list(dict.fromkeys(s.metadata.model_id for s in staged))

    def switch_model(self, app_dir: Path, model_request: ModelRequest) -> bool:
        """Replace the model(s) bundled in an already-fetched app, on confirmation.

        Returns True when the models were replaced, and False when there is
        nothing to switch. Declining raises.
        """
        logger.debug(
            "switch_model('%s'): app_dir=%s, model_request=%r",
            self.id,
            app_dir,
            model_request,
        )
        if not app_dir.is_dir():
            logger.debug("No app fetched at %s; nothing to switch", app_dir)
            return False
        if self.bundles(app_dir, model_request):
            logger.debug("'%s' already bundles %r", self.id, model_request)
            return False

        selections = self._validate_model_request(
            model_request,
            no_model_hint="There is no bundled model to switch.",
        )
        bundled = sorted({b.model_id for b in self.bundled_models(app_dir)})
        existing = f"model '{', '.join(bundled)}'" if bundled else "no model"
        if not confirm(
            f"'{app_dir.as_posix()}' already exists with {existing}. "
            f"Bundle {model_request} into it?"
        ):
            named = f" ({', '.join(bundled)})" if bundled else ""
            raise InvalidArgumentError(
                f"Model replace declined. Re-run without the model option to use "
                f"the bundled model{named}."
            )

        with tempfile.TemporaryDirectory() as _tmp:
            tmp = Path(_tmp)
            logger.debug("Using temporary staging directory %s", tmp)
            model_ids = self._bundle_models(selections, tmp, app_dir)

        logger.info("Switched '%s' to model '%s'.", self.id, ", ".join(model_ids))
        return True

    def fetch(
        self,
        dest: Path,
        model_request: ModelRequest | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Download and extract app source. Returns the extraction path.

        If the destination already exists, ``overwrite`` removes it and fetches
        in place; otherwise the app is saved to a non-colliding ``-N`` sibling.
        """
        logger.debug(
            "fetch('%s'): dest=%s, model_request=%r", self.id, dest, model_request
        )
        app_dest = dest / self.id

        if app_dest.exists():
            if overwrite:
                logger.info("%s already exists, overwriting.", app_dest)
                shutil.rmtree(app_dest)
            else:
                new_dest = get_next_free_path(app_dest)
                logger.info(
                    "%s already exists, saving to %s instead.", app_dest, new_dest
                )
                app_dest = new_dest

        logger.debug("Model required=%s", model_request is not None)

        with tempfile.TemporaryDirectory() as _tmp:
            tmp = Path(_tmp)
            logger.debug("Using temporary staging directory %s", tmp)

            # Validate the request before downloading anything, then build the
            # app with its models in tmp and move it to app_dest.
            selections = None
            if model_request is not None:
                selections = self._validate_model_request(
                    model_request,
                    no_model_hint=f"Re-run without --model:\n  qai-hub-apps fetch {self.id}",
                )

            staged = self._stage_app(tmp)

            if selections is not None:
                self._bundle_models(selections, tmp, staged)

            self._write_manifest(staged)

            logger.debug("Moving staged app from %s to %s", staged, app_dest)
            shutil.move(staged, app_dest)

        logger.debug("fetch('%s') complete: %s", self.id, app_dest)
        return app_dest

    def _write_manifest(self, app_dir: Path) -> None:
        """Record the versions that fetched this app, keeping any model provenance."""
        manifest = Manifest.load(app_dir, self.id)
        manifest.qai_hub_models_version = self.qaihm_version or str(QAIHM_VERSION)
        manifest.registry_version = Registry.load().version
        manifest.fetched_at = datetime.now(timezone.utc).isoformat()
        manifest.write(app_dir)

    def __repr__(self) -> str:
        banner_lines = [self.name]
        if self.app_repo_url:
            banner_lines.append(self.app_repo_url)
        width = max(len(line) for line in banner_lines) + 4
        out = ["+" + "=" * width + "+"]
        out += [f"| {line:^{width - 2}} |" for line in banner_lines]
        out.append("+" + "=" * width + "+")
        out.append("")

        if deprecation := self.deprecation_message():
            out.append(f"\u26a0  DEPRECATED: {deprecation}")
            out.append("")

        if self.description:
            desc_table = PrettyTable()
            desc_table.title = "Description"
            desc_table.header = False
            desc_table.align = "l"
            desc_table.add_row([self.description])
            wrap_table_column(desc_table, 0)
            out.append(str(desc_table))
            out.append("")

        metadata_table = PrettyTable()
        metadata_table.title = "Metadata"
        metadata_table.header = False
        metadata_table.align = "l"
        for label, value in self.detail_fields():
            metadata_table.add_row([label, value])
        wrap_table_column(metadata_table, 1, wrap_on_commas=True)
        out.append(str(metadata_table))
        out.append("")
        out.append(str(self.supported_models_table()))
        return "\n".join(out)

    def supported_models_table(self) -> PrettyTable:
        """A model x app component grid of the model component filling each cell.

        A model with a single component shows ``✓``. An app with a single
        component lists its models instead.
        """
        components = list(self.supported_models.models)
        table = PrettyTable()
        table.title = "Supported Models"
        if len(components) == 1:
            table.header = False
            table.align = "l"
            refs = self.supported_models.models[components[0]]
            table.add_row([", ".join(str(ref) for ref in refs)])
            wrap_table_column(table, 0, wrap_on_commas=True)
            return table
        table.field_names = ["Model", *components]
        table.align = "l"
        for model_id in self.model_ids:
            row = [model_id]
            for component in components:
                cells = []
                for ref in self.supported_models.models[component]:
                    if ref.model_id != model_id:
                        continue
                    cells.append(ref.component_key or "\u2713")
                row.append(", ".join(cells))
            table.add_row(row)
        return table

    def detail_fields(self) -> list[tuple[str, str]]:
        fields: list[tuple[str, str]] = [
            ("ID", self.id or "-"),
            ("Type", self.app_type.value),
        ]
        if self.languages:
            fields.append(
                ("Languages", ", ".join(str(l.value) for l in self.languages))
            )
        if self.runtime:
            fields.append(("Runtime", self.runtime[0]))
        if self.domain:
            fields.append(("Domain", self.domain))
        if self.use_case:
            fields.append(("Use Case", self.use_case))
        if self.precisions:
            fields.append(("Precision", self.precisions[0]))
        if self.supported_devices:
            fields.append(("Supported Devices", ", ".join(self.supported_devices)))
        fields.append(("AI Hub Models", self.qaihm_version or str(QAIHM_VERSION)))
        return fields


class Registry:
    """CLI-layer wrapper around AppRegistry. Singleton — one instance per process."""

    _instance: Registry | None = None

    def __init__(self, raw: AppRegistry) -> None:
        self._raw = raw
        self._apps = {a.id: _make_app(a) for a in raw.apps}
        logger.debug(
            "Registry initialized: version=%s, %d app(s)",
            raw.version or "dev",
            len(self._apps),
        )

    @classmethod
    def load(cls, path: str | Path | None = None) -> Registry:
        """Load and return the singleton Registry instance.

        Parameters
        ----------
        path:
            Path to registry.yaml. If None, resolves via ensure_registry()
            (bundled file -> local cache -> S3 download).

        Returns
        -------
        Registry
            The singleton Registry instance.

        Note
        ----
        This is a process-level singleton. If called a second time with a
        different path, the cached instance is returned unchanged. In practice
        load() is called exactly once per process — either with no path (default
        registry) or with an explicit path from ``--registry`` CLI arg.
        """
        if cls._instance is None:
            if path is None:
                logger.debug("No registry path given; resolving via ensure_registry()")
                path = ensure_registry(__version__)
            logger.debug("Loading registry from %s", path)
            cls._instance = cls(AppRegistry.from_yaml(Path(path)))
        else:
            logger.debug("Reusing existing Registry singleton")
        return cls._instance

    @property
    def apps(self) -> ValuesView[App]:
        return self._apps.values()

    def find_by_id(self, app_id: str) -> App:
        logger.debug("Looking up app by id '%s'", app_id)
        app = self._apps.get(app_id.lower())
        if app is None:
            logger.debug("App '%s' not found in registry", app_id)
            raise AppNotFoundError(app_id)
        return app

    def filter(self, app_filter: AppFilter) -> list[App]:
        """Return the apps matching *app_filter*, in registry order.

        Parameters
        ----------
        app_filter
            The criteria to match against.

        Returns
        -------
        list[App]
            The matching apps.
        """
        return [app for app in self.apps if app_filter.matches(app)]

    @property
    def version(self) -> str:
        return self._raw.version or "dev"

    def fetch_app(
        self,
        app_id: str,
        dest: Path,
        model_request: ModelRequest | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Find app by ID and download + extract it. Returns the extraction path."""
        logger.debug("fetch_app('%s') -> dest=%s", app_id, dest)
        app = self.find_by_id(app_id)

        deprecation = app.deprecation_message()
        if deprecation:
            logger.warning("%s", deprecation)

        if not is_app_supported(app):
            logger.warning("This app may not be supported on the current device.")

        return app.fetch(dest, model_request=model_request, overwrite=overwrite)


def _make_app(info: AppInfo) -> App:
    """Return the appropriate App subclass based on the app's languages."""
    if AppLanguage.PYTHON in info.languages:
        from qai_hub_apps.registry.python_app import PythonApp

        logger.debug("Creating PythonApp for '%s'", info.id)
        return PythonApp(info)
    logger.debug("Creating App for '%s'", info.id)
    return App(info)
