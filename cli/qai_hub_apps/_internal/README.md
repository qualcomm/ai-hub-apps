# qai_hub_apps._internal

Internal build, test, and CI tooling for Qualcomm® AI Hub Apps. This package provides utilities
for bundling apps, parsing app metadata, running on-device tests, and generating the CLI registry.

## Installation

This subpackage is dev-only: it is excluded from the released `qai-hub-apps` wheel and is
importable only from a source checkout. It must be installed in editable mode from the
repository root, since it resolves paths relative to the repo tree at runtime:

```bash
pip install -e 'cli/[dev]'   # or: bash tools/setup_env.sh
```

## Package structure

```
qai_hub_apps._internal/
├── configs/          # YAML config loaders (info.yaml, registry.yaml, asset_bases.yaml)
├── bundlers/         # App packaging — Python source + shell scripts —> zip
├── utils/
│   ├── paths.py      # REPOSITORY_ROOT, APPS_ROOT, get_all_apps(), find_app_dir()
│   ├── versions.py   # versions.env parsing (load_versions), is_dev
│   └── aws/          # S3 credential validation and download helpers
├── qdc/              # Qualcomm Device Cloud job submission and polling
├── scripts/          # CLI entry points (generate_registry, generate_app_scripts, publish_wheel_s3) + build/launch script templates/
└── test/             # pytest fixtures and integration tests
```

## Key APIs

| Function / Class | Module | Purpose |
|---|---|---|
| `QAIHAAppInfo.from_app(path)` | `configs/info_yaml.py` | Load and validate `info.yaml` for an app |
| `bundle_app(app, output_dir, ...)` | `bundlers/__init__.py` | Bundle an app (by ID or path) into a directory, or a zip with `make_zip=True` |
| `get_all_apps()` | `utils/paths.py` | Yield paths to every app directory in the repo |
| `find_app_dir(app_id)` | `utils/paths.py` | Locate an app directory by its ID |
| `load_versions()` | `utils/versions.py` | Load SDK / tool version pins from `versions.env` |
| `AssetBases.load()` | `configs/asset_bases_yaml.py` | Load S3 and GitHub base URLs |

## CLI scripts

```bash
# Generate registry.yaml from all published apps (optionally build + upload to S3)
python -m qai_hub_apps._internal.scripts.generate_registry --output_dir cli/qai_hub_apps/

# Generate each in-scope app's build.sh/.ps1 and launch.sh/.ps1 from the Jinja
# templates (see CONTRIBUTING.md "Building Apps" / "Running Apps"). CI regenerates
# with --scope test.
python -m qai_hub_apps._internal.scripts.generate_app_scripts --scope test
```

## Configuration files

| File | Class | Description |
|---|---|---|
| `apps/<id>/info.yaml` | `QAIHAAppInfo` | App metadata — name, languages, models, status, etc. |
| `apps/asset_bases.yaml` | `AssetBases` | S3 bucket base and GitHub repo base URLs |

## `info.yaml` schema constraints

### `supported_models`

Apps declare their models only through `supported_models` (see CONTRIBUTING.md).
Each component has its own destination path, so components may live in different
directories. Apps with `disable_cli_model_fetch: true` leave every path empty.
