# AGENTS.md

## Project Shape

- Python package under `src/tst_sim_tools`, generated from the NSLS-II Copier template `gh:NSLS2/nsls2-tools-template`; answers live in `.copier-answers.yml` (do not edit by hand). Pull template updates with `pixi run -e dev update-template` from a clean tree.
- `src/tst_sim_tools/startup.py` is the runtime entrypoint: it creates the Bluesky `RunEngine`, subscribes a `TiledWriter`, exposes common Bluesky plans/stubs plus BMM-specific plans, and instantiates the simulated XRT devices. `BestEffortCallback` is imported for the interactive namespace but is not subscribed there.
- Device code is split by abstraction: `devices/detectors.py` contains the XRT screen detector/acquisition/HDF data logic; `devices/mirrors.py` contains optical-element, toroid, and parabolical mirror signals; `devices/materials.py`, `devices/sources.py`, and `devices/slits.py` contain silicon crystal metadata, wiggler source controls, and rectangular aperture controls.
- `plans/bmm.py` contains BMM XRT energy-change and energy-scan plans; `analysis/image.py` contains detector-image metrics; `agents/energy_alignment.py` builds Bluesky Adaptive agents for energy-dependent alignment: `build_re_agent` (local `RunEngine`) and `build_qs_agent` (Queue Server). Both score each suggestion's detector images read from Tiled through `bluesky_adaptive.evaluation.per_suggestion`, rejecting runs whose stop document's `exit_status` is not `"success"`; the Queue Server agent maps queue items to runs with `TiledQueueItemRuns` and `per_run`, searching Tiled for the `start["queue_server"]["queue_item_uid"]` that the worker records (bluesky-queueserver 0.0.26+).

## Environment And Commands

- Use Pixi as the source of truth: the workspace is `pixi.toml` (not `[tool.pixi]` in `pyproject.toml`); the lockfile is checked in and marked generated/binary in `.gitattributes`. Solves skip packages published in the last 7 days except the `[workspace.exclude-newer.exemptions]` (conda) and `[workspace.pypi-exclude-newer.exemptions]` (PyPI).
- Python packages come from PyPI via `[pypi-dependencies]` (installed by uv). Conda-forge supplies only `python`, `ca-certificates`, and `pyside6` (PyPI PySide6 6.10+ wheels need glibc 2.34). Add new Python deps as PyPI deps, not conda deps.
- The startup modules' runtime dependencies are the package's `startup` extra in `pyproject.toml`, which the `profile` feature installs (`tst-sim-tools` with `extras = ["startup"]`). It pins bluesky-queueserver to the `thopkins32/bluesky-queueserver` fork for controller-fronted mode and `@plan_contract`.
- The platform is declared as `linux-64-glibc228` (linux-64 with glibc 2.28, RHEL 8) so uv can select `manylinux_2_28` wheels.
- `bluesky-adaptive` is a direct reference to its GitHub `main` for unreleased features; the lockfile pins the resolved commit. Hatch allows direct references (`allow-direct-references`), but PyPI rejects them, so `publish-pypi.yml` cannot publish until the dependency points at a release.
- Environments: `default` (package only), `dev` (profile + terminal + dev tools), `terminal` (interactive startup, Python 3.12), `qs` (Queue Server, Python 3.12), `py311`/`py312`/`py313` (CI matrix), and `ioc` (XRT IOC, no package install).
- Dev tasks: `pixi run -e dev lint` (pre-commit: ruff format/check, pyright, import-linter, nbstripout, mdformat), `pixi run -e dev tests` (pytest with coverage, excluding `integration`-marked tests), and `pixi run -e dev test-integration`.
- Pytest runs doctests over `src` and tests over `tests`, turns warnings into errors, blocks non-Unix sockets via pytest-socket, and ignores `src/tst_sim_tools/startup` because importing it builds the live namespace.
- Runtime startup tasks are in the `profile` feature: `pixi run -e terminal start-local`, `pixi run -e terminal start-staging`, and `pixi run -e terminal start`.
- Queue Server tasks are `pixi run -e qs qs-server-local` and `pixi run -e qs http-server-local`. The manager task uses Redis at `localhost:6379`, ZMQ control/info ports `tcp://127.0.0.1:60615` and `tcp://127.0.0.1:60625`, startup script `src/tst_sim_tools/startup/collection.py`, and permissions/device/plan output paths under `/tmp/bsqs`; `/tmp/bsqs` and `/tmp/bsqs/user_group_permissions.yaml` must exist before the manager starts. The HTTP server task listens on `http://localhost:60611` with single-user API key `secret`. `build_qs_agent` must read the Tiled server that the worker's `TiledWriter` writes to (the same `TILED` choice).
- Bluesky Adaptive does not enable queue autostart: Queue Server agents only progress while the queue runs, e.g. after `RM.queue_autostart(True)`.
- The XRT IOC runs with `pixi run -e ioc python iocs/xrt_xml_ioc.py --xml iocs/bmm.xml --prefix 'XF:31ID1-XRT{BMM:01}'`, the prefix the startup devices expect.
- CI: `.github/workflows/ci.yml` runs pre-commit plus `tests` and `hatch build` on Python 3.11–3.13; `daily-integration-tests.yml` runs `test-integration`; `publish-pypi.yml` publishes releases via PyPI trusted publishing; `refresh-lockfile.yml` opens a monthly `pixi update` PR.

## Runtime Gotchas

- `startup/storage.py` reads `TILED` with `int(os.getenv("TILED", "0"))`; direct imports default to local Tiled storage. Use the Pixi startup tasks or set `TILED=0`, `1`, or `2` explicitly.
- `TILED=0` runs a local Tiled server (`tiled.client.simple`) whose catalog and detector files are in `storage.data_directory`, a new `tst_testing-*` temporary directory per process, removed when the process exits (a `multiprocessing.util.Finalize`, which also runs when RE Manager's forked worker exits); `TILED=1` connects to `https://tiled-staging.nsls2.bnl.gov` at `tst/raw`; `TILED=2` connects to `https://tiled.nsls2.bnl.gov` at `tst/migration`.
- Detectors write their files where the chosen Tiled server reads them: `storage.data_directory` is the temporary directory for `TILED=0` and `/nsls2/data/tst/legacy` otherwise.
- `startup/controller.py` is the namespace RE Manager loads behind bluesky-controller (`--controller-fronted=ON --startup-module tst_sim_tools.startup.controller`, with `startup/controller_permissions.yaml`). It offers `tst_count`, `bmm_change_energy` and `bmm_scan_energy` under plan contracts; the permissions name these functions and every device a contract's device map names.
- Keep the `_ophyd_aioca._use_pyepics_context_if_imported = lambda: None` workaround in `startup.py` unless replacing it with a verified fix; the comment says it prevents aioca/ophyd-async timeouts against caproto IOCs after RunEngine imports pyepics.
- Detector HDF resources are hard-coded to dataset `/entry/data/data`, `join_method="stack"`, and output paths from `YMDPathProvider(UUIDFilenameProvider(), data_directory)`, i.e. `<data_directory>/<data key>/YYYY/MM/DD/<uuid>.h5`.
- `acquire_with_energy_scan` acquires through `bluesky_adaptive.plans.default_acquire`: every suggestion needs an `_id`, multi-point batches may be reordered, and the IDs in acquisition order are recorded as `start["bluesky-adaptive"]["acquisition_order"]`. Each suggestion owns `len(energies)` consecutive `"primary"` rows, which `TiledEnergyScanImages` groups after the run's stop document reaches Tiled.
- `startup/collection.py` calls `nslsii.configure_bluesky_json_logging(ipython=get_ipython(), RE=RE)` before devices connect. It writes `<user>-<pid>.log.jsonl` and `<user>-<pid>.documents.jsonl` to `$BLUESKY_JSON_LOG_DIR` (default `/var/log/bluesky`); the directory must already exist, otherwise nslsii emits a `UserWarning` and skips the files.

## Style And Config

- Ruff uses line length 125, NumPy docstring convention, preview linting, and strict selections including docstrings, pep8-naming, pyupgrade, private imports, root logger calls, and `assert`.
- `tests/**/*` are configured to ignore `SLF001`, `S101`, and docstring rules.
- Pyright (standard mode) suppresses diagnostics under `iocs/`; the standalone caproto IOC has known type errors.
- `src/tst_sim_tools/startup/collection.py` and `startup/devices.py` intentionally ignore `F401` because they build interactive startup namespaces; do not remove imports only because they look unused there. `startup/controller.py` ignores `F403` for its star import of the collection namespace.
- Python support is `>=3.11,<3.14`, but the `terminal` and `qs` environments pin Python 3.12 through the `py312` feature.
