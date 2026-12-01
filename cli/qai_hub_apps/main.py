# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
import argparse
import logging
import sys
from pathlib import Path

from qai_hub_models_cli.args import flatten_multi_arg

from qai_hub_apps import PACKAGE_NAME, __version__, _is_dev
from qai_hub_apps.commands.fetch import run_fetch
from qai_hub_apps.commands.list_apps import run_info, run_list
from qai_hub_apps.configs.model_asset import ModelRequest
from qai_hub_apps.errors import (
    AppNotFoundError,
    InvalidArgumentError,
    QAIHubAppsError,
    RegistryNotFoundError,
)
from qai_hub_apps.experimental import add_experimental_parser, is_enabled
from qai_hub_apps.experimental.commands.build import resolve_app_from_dir, run_build
from qai_hub_apps.experimental.commands.configure import run_configure
from qai_hub_apps.experimental.commands.run import run_run
from qai_hub_apps.experimental.commands.switch_model import run_switch_model
from qai_hub_apps.logging_utils import configure_logging
from qai_hub_apps.registry import AppFilter, Registry, build_app_filter
from qai_hub_apps.user_config import get_configured_device
from qai_hub_apps.utils.devices import resolve_device_info
from qai_hub_apps.utils.scripts import set_non_interactive
from qai_hub_apps.utils.updates import check_for_update

logger = logging.getLogger(__name__)

#: Value ``list --device`` takes when passed with no argument: use the device
#: from ``qai-hub-apps configure``. No real device is named this.
USE_CONFIGURED_DEVICE = "<configured>"


def _resolve_model_request(
    model: str | None,
    model_id: str | None,
    model_path: Path | None,
    chipset: str | None,
    device: str | None,
) -> ModelRequest | None:
    """Build a ModelRequest from the --model / --model-id / --model-path args.

    --model-id and --model-path are explicit. Plain --model is auto-resolved per
    entry: an existing path is treated as a local export, otherwise as a model
    ID. (A --model value that is both a supported model and a path is rejected
    later, in App.fetch, with a hint to use the explicit flags.)

    --chipset and --device are mutually exclusive (enforced by argparse).
    """
    if model_id is not None:
        return ModelRequest(
            model_arg=model_id, kind="id", chipset=chipset, device=device
        )
    if model_path is not None:
        return ModelRequest(model_arg=str(model_path), kind="path")
    if model is None:
        return None
    return ModelRequest(model_arg=model, kind="auto", chipset=chipset, device=device)


def _resolve_list_device(device: str | None) -> str | None:
    """Resolve ``list --device [DEVICE]`` to a canonical AI Hub device name.

    Parameters
    ----------
    device
        The raw flag value, or ``USE_CONFIGURED_DEVICE`` when it was passed
        without one.

    Returns
    -------
    str | None
        The device name to filter on, or None when the flag was not passed.

    Raises
    ------
    InvalidArgumentError
        If no device is configured, or *device* is not a known AI Hub device.
    """
    if device is None:
        return None
    if device != USE_CONFIGURED_DEVICE:
        return resolve_device_info(device).name
    configured = get_configured_device()
    if configured is None:
        raise InvalidArgumentError(
            "No target device configured. Run 'qai-hub-apps configure' to set "
            "one, or pass '--device NAME'."
        )
    return configured.name


def _resolve_app_filter(args: argparse.Namespace) -> AppFilter:
    """Build the ``list`` command's filter from parsed args."""
    return build_app_filter(
        app_type=flatten_multi_arg(args.app_type),
        language=flatten_multi_arg(args.language),
        runtime=flatten_multi_arg(args.runtime),
        domain=flatten_multi_arg(args.domain),
        use_case=flatten_multi_arg(args.use_case),
        precision=flatten_multi_arg(args.precision),
        model=flatten_multi_arg(args.model),
        device=_resolve_list_device(args.device),
    )


def _resolve_app_target(
    command: str,
    app: str | None,
    app_id: str | None,
    app_path: Path | None,
    output_dir: Path,
    overwrite: bool,
    registry: Registry,
) -> tuple[str | None, Path | None]:
    """Resolve the build target into an (app_id, app_path) pair.

    --app-id and --app-path are explicit. The positional ``app`` is auto-resolved:
    an existing directory is treated as a fetched app path, otherwise as an app
    ID. With no app given, the current directory is used if it is an app.
    """
    logger.debug(
        "resolve_app_target: command=%s, app=%s, app_id=%s, app_path=%s, output_dir=%s",
        command,
        app,
        app_id,
        app_path,
        output_dir,
    )
    if app is None and app_id is None and app_path is None:
        logger.debug("No app given; checking %s for an app", Path.cwd())
        try:
            cwd_app = resolve_app_from_dir(Path.cwd(), registry)
        except InvalidArgumentError as e:
            raise InvalidArgumentError(
                "No app given and the current directory is not an app. Pass an app "
                "ID or path (APP_ID_OR_PATH, --app-id or --app-path), or run from "
                "inside a fetched app."
            ) from e
        logger.info("Using app '%s' in the current directory.", cwd_app.id)
        return None, Path.cwd()
    app_id, app_path = _resolve_named_target(app, app_id, app_path, overwrite)
    if app_id is None:
        return app_id, app_path
    logger.debug("Checking that output dir %s is not already an app", output_dir)
    try:
        existing = resolve_app_from_dir(output_dir, registry).id
    except AppNotFoundError as e:
        existing = e.app_id
    except InvalidArgumentError:
        logger.debug("Output dir %s is not an app", output_dir)
        return app_id, app_path
    raise InvalidArgumentError(
        f"Cannot fetch '{app_id}' into '{output_dir.resolve().as_posix()}' because it "
        f"is already app '{existing}'. Run 'qai-hub-apps {command}' without an app "
        "name to use it, or pass a different --output-dir."
    )


def _resolve_named_target(
    app: str | None,
    app_id: str | None,
    app_path: Path | None,
    overwrite: bool,
) -> tuple[str | None, Path | None]:
    """Resolve an explicitly given app into an (app_id, app_path) pair."""
    if app is None:
        return app_id, app_path
    if Path(app).exists():
        if overwrite:
            raise InvalidArgumentError(
                f"--overwrite has no effect when building an existing directory: "
                f"'{app}' is a local path ({Path(app).resolve()}), which is built in place. "
                f"Drop --overwrite to build it as-is, or pass '--app-id {app}' "
                f"to fetch the app (overwriting any existing copy) and build it."
            )
        logger.debug("Auto-resolved '%s' to existing path", app)
        return None, Path(app)
    logger.debug("Auto-resolved '%s' to app id", app)
    return app, None


def _split_passthrough(argv: list[str]) -> tuple[list[str], list[str]]:
    """Split argv at the first ``--``; the tail is passed through to the run target."""
    if "--" in argv:
        sep = argv.index("--")
        return argv[:sep], argv[sep + 1 :]
    return argv, []


def main() -> None:
    epilog = (
        "Examples:\n"
        "  qai-hub-apps list                   List all available apps\n"
        "  qai-hub-apps list --type android    List only the Android apps\n"
        "  qai-hub-apps info <app_id>          Show details for an app\n"
        "  qai-hub-apps fetch <app_id>         Download an app's source\n"
    )
    parser = argparse.ArgumentParser(
        prog=PACKAGE_NAME,
        description="CLI for browsing and downloading Qualcomm® AI Hub Apps.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=epilog,
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )

    log_group = parser.add_mutually_exclusive_group()
    log_group.add_argument(
        "--log-level",
        dest="log_level",
        choices=["debug", "info", "error"],
        default=None,
        help="Logging verbosity (overrides QAI_HUB_APPS_LOG_LEVEL; default: info)",
    )
    log_group.add_argument(
        "-v",
        "--verbose",
        dest="log_level",
        action="store_const",
        const="debug",
        help="Show debug-level diagnostics (same as --log-level debug)",
    )
    log_group.add_argument(
        "-q",
        "--quiet",
        dest="log_level",
        action="store_const",
        const="error",
        help="Only show errors (same as --log-level error)",
    )

    subparsers = parser.add_subparsers(dest="command")

    def add_registry_arg(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--registry",
            type=Path,
            default=None,
            help="Path to registry.yaml (defaults to bundled registry)"
            if _is_dev()
            else argparse.SUPPRESS,
        )

    def add_list_filter_args(p: argparse.ArgumentParser) -> None:
        """Add the filter flags to the ``list`` command."""

        def add_filter(
            flag: str,
            metavar: str,
            subject: str,
            known: str,
            dest: str | None = None,
        ) -> None:
            p.add_argument(
                flag,
                dest=dest,
                nargs="+",
                action="append",
                default=None,
                metavar=metavar,
                help=f"Filter by {subject}; an app matches any of the given "
                f"values. May be repeated or given multiple values. {known}",
            )

        add_filter(
            "--type",
            "TYPE",
            "app type",
            "Values: android, windows, ubuntu",
            dest="app_type",
        )
        add_filter(
            "--language",
            "LANGUAGE",
            "implementation language",
            "Values: Python, C++ (or cpp), Java, Kotlin, Go",
        )
        add_filter(
            "--runtime", "RUNTIME", "inference runtime", "e.g. tflite, onnx, genie"
        )
        add_filter("--domain", "DOMAIN", "domain", "e.g. Audio, Computer Vision")
        add_filter("--use-case", "USE_CASE", "use case", "e.g. Object Detection")
        add_filter("--precision", "PRECISION", "model precision", "e.g. float, w8a8")
        add_filter(
            "--model",
            "MODEL",
            "a model the app supports (substring match)",
            "e.g. whisper, llama",
        )
        # --device leans on the experimental 'configure' command for its
        # no-value form, so it is gated while that command is.
        if not is_enabled():
            p.set_defaults(device=None)
            return
        p.add_argument(
            "--device",
            dest="device",
            nargs="?",
            default=None,
            const=USE_CONFIGURED_DEVICE,
            metavar="DEVICE",
            help="Filter to apps supporting an AI Hub device. With no value, "
            "uses the device set by 'qai-hub-apps configure'",
        )

    def add_app_id_arg(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "app_id",
            help="App ID (from 'qai-hub-apps list')",
        )

    def add_model_args(p: argparse.ArgumentParser) -> None:
        """Add the model-selection and download-target flags."""
        model_group = p.add_mutually_exclusive_group()
        model_group.add_argument(
            "--model",
            dest="model",
            default=None,
            metavar="MODEL_ID_OR_PATH",
            help="Model to bundle: a model ID to download (must be supported by the app), "
            "or a path to a locally-exported model (directory or .zip). "
            "For apps with several model components, set each one with "
            "COMPONENT:MODEL[,COMPONENT:MODEL...], where MODEL is a model ID, "
            "MODEL_ID:COMPONENT_KEY or a path. "
            "Use --model-id or --model-path to be explicit",
        )
        model_group.add_argument(
            "--model-id",
            dest="model_id",
            default=None,
            metavar="MODEL_ID",
            help="Model ID to download (must be supported by the app); "
            "COMPONENT:MODEL_ID[:COMPONENT_KEY],... for apps with several components",
        )
        model_group.add_argument(
            "--model-path",
            dest="model_path",
            default=None,
            type=Path,
            metavar="PATH",
            help="Path to a locally-exported model (directory or .zip); "
            "COMPONENT:PATH,... for apps with several components",
        )
        target_group = p.add_mutually_exclusive_group()
        target_group.add_argument(
            "--chipset",
            dest="chipset",
            default=None,
            metavar="CHIPSET",
            help="Chipset to target when downloading model (must be supported by the app)",
        )
        target_group.add_argument(
            "--device",
            dest="device",
            default=None,
            metavar="DEVICE",
            help="Device to target when downloading model (must be supported by the app)",
        )

    def add_fetch_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "-o",
            "--output-dir",
            dest="output_dir",
            type=Path,
            default=Path.cwd(),
            help="Output directory (default: current directory)",
        )
        add_model_args(p)
        p.add_argument(
            "--overwrite",
            dest="overwrite",
            action="store_true",
            help="Overwrite the app in place if it already exists in the output "
            "directory (default: save a separate numbered copy)",
        )
        p.add_argument(
            "-y",
            "--yes",
            dest="assume_yes",
            action="store_true",
            help="Assume yes for all prompts, including the app scripts' install "
            "prompts (installs system packages and SDKs without asking)",
        )

    def add_app_action_args(p: argparse.ArgumentParser, verb: str) -> None:
        """Add the shared app-target + fetch + docker/clean args to build/run."""
        add_registry_arg(p)
        app_group = p.add_mutually_exclusive_group()
        app_group.add_argument(
            "app",
            nargs="?",
            default=None,
            metavar="APP_ID_OR_PATH",
            help=f"App to {verb}: an app ID to fetch-and-{verb} (from "
            "'qai-hub-apps list'), or a path to an already-fetched app directory (default: the current directory). "
            "Use --app-id or --app-path to be explicit",
        )
        app_group.add_argument(
            "--app-id",
            dest="app_id",
            default=None,
            metavar="APP_ID",
            help=f"App ID to {verb} (from 'qai-hub-apps list'); fetched first if "
            "needed",
        )
        app_group.add_argument(
            "--app-path",
            dest="app_path",
            default=None,
            type=Path,
            metavar="PATH",
            help=f"Path to an already-fetched app directory to {verb} in place",
        )
        add_fetch_args(p)
        p.add_argument(
            "--no-docker",
            dest="no_docker",
            action="store_true",
            help=f"{verb.capitalize()} natively on the host instead of using Docker",
        )
        p.add_argument(
            "--clean",
            dest="clean",
            action="store_true",
            help="Cleanup prior build artifacts before building",
        )

    list_parser = subparsers.add_parser(
        "list",
        help="List available apps",
        description="List available apps. Filter flags are ANDed, values within "
        "one flag are ORed, and matching is case-insensitive.",
    )
    add_registry_arg(list_parser)
    add_list_filter_args(list_parser)

    info_parser = subparsers.add_parser("info", help="Show details for an app")
    add_registry_arg(info_parser)
    add_app_id_arg(info_parser)

    fetch_parser = subparsers.add_parser(
        "fetch", help="Download and extract an app's source"
    )
    add_registry_arg(fetch_parser)
    add_app_id_arg(fetch_parser)
    add_fetch_args(fetch_parser)

    build_parser = add_experimental_parser(subparsers, "build", help="Build an app")
    add_app_action_args(build_parser, "build")

    run_parser = add_experimental_parser(subparsers, "run", help="Run an app")
    add_app_action_args(run_parser, "run")

    test_parser = add_experimental_parser(
        subparsers, "test", help="Run an app's on-device test"
    )
    add_app_action_args(test_parser, "test")

    switch_parser = add_experimental_parser(
        subparsers,
        "switch-model",
        help="Switch the model in an already-fetched app",
    )
    add_registry_arg(switch_parser)
    switch_parser.add_argument(
        "app_path",
        type=Path,
        metavar="APP_PATH",
        help="Path to an already-fetched app directory",
    )
    add_model_args(switch_parser)
    switch_parser.add_argument(
        "-y",
        "--yes",
        dest="assume_yes",
        action="store_true",
        help="Replace the bundled model without asking",
    )

    configure_parser = add_experimental_parser(
        subparsers, "configure", help="Configure the target device"
    )
    configure_parser.add_argument(
        "--device",
        dest="device",
        default=None,
        metavar="DEVICE",
        help="Device name to set as the target (default: prompt to pick one)",
    )
    configure_parser.add_argument(
        "--show",
        dest="show",
        action="store_true",
        help="Show the currently configured device and exit",
    )

    argv, app_args = _split_passthrough(sys.argv[1:])
    args = parser.parse_args(argv)

    configure_logging(args.log_level)

    if getattr(args, "assume_yes", False):
        set_non_interactive()

    if args.command in ("fetch", "build", "run", "test", "switch-model") and (
        args.chipset or args.device
    ):
        cmd_parser = {
            "fetch": fetch_parser,
            "switch-model": switch_parser,
            "build": build_parser,
            "run": run_parser,
            "test": test_parser,
        }[args.command]
        flag = "--chipset" if args.chipset else "--device"
        if args.model_path is not None:
            cmd_parser.error(f"{flag} cannot be used with --model-path")
        if args.model is None and args.model_id is None:
            cmd_parser.error(f"{flag} requires --model or --model-id")
        if args.command in ("run", "test") and args.chipset:
            cmd_parser.error("--chipset cannot be used with run/test; pass --device.")

    if args.command == "switch-model" and (
        args.model is None and args.model_id is None and args.model_path is None
    ):
        switch_parser.error("one of --model, --model-id or --model-path is required")

    registry_path = getattr(args, "registry", None)

    if args.command not in (
        "list",
        "info",
        "fetch",
        "build",
        "run",
        "test",
        "configure",
        "switch-model",
    ):
        parser.print_help()
        return

    try:
        if registry_path is not None and not registry_path.exists():
            raise RegistryNotFoundError(registry_path)

        registry = Registry.load(registry_path)

        if args.command == "list":
            run_list(registry, _resolve_app_filter(args))
        elif args.command == "info":
            run_info(args.app_id, registry)
        elif args.command == "fetch":
            model_request = _resolve_model_request(
                args.model, args.model_id, args.model_path, args.chipset, args.device
            )
            run_fetch(
                args.app_id,
                args.output_dir,
                registry,
                model_request,
                overwrite=args.overwrite,
            )
        elif args.command == "build":
            model_request = _resolve_model_request(
                args.model, args.model_id, args.model_path, args.chipset, args.device
            )
            app_id, app_path = _resolve_app_target(
                args.command,
                args.app,
                args.app_id,
                args.app_path,
                args.output_dir,
                args.overwrite,
                registry,
            )
            run_build(
                app_id,
                app_path,
                args.output_dir,
                registry,
                model_request,
                use_docker=not args.no_docker,
                clean=args.clean,
                overwrite=args.overwrite,
            )
        elif args.command in ("run", "test"):
            model_request = _resolve_model_request(
                args.model, args.model_id, args.model_path, args.chipset, args.device
            )
            app_id, app_path = _resolve_app_target(
                args.command,
                args.app,
                args.app_id,
                args.app_path,
                args.output_dir,
                args.overwrite,
                registry,
            )
            run_run(
                app_id,
                app_path,
                args.output_dir,
                registry,
                model_request,
                use_docker=not args.no_docker,
                clean=args.clean,
                overwrite=args.overwrite,
                app_args=app_args,
                test=args.command == "test",
            )
        elif args.command == "switch-model":
            model_request = _resolve_model_request(
                args.model, args.model_id, args.model_path, args.chipset, args.device
            )
            assert model_request is not None
            run_switch_model(args.app_path, registry, model_request)
        elif args.command == "configure":
            run_configure(args.device, show=args.show)
    except QAIHubAppsError as e:
        logger.error(str(e))  # noqa: TRY400
        sys.exit(1)
    finally:
        check_for_update()


if __name__ == "__main__":  # pragma: no cover
    main()
