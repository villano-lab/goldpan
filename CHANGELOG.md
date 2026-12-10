# Changelog

All notable changes to goldpan. The format follows [Keep a Changelog](https://keepachangelog.com/), the versions follow [semantic versioning](https://semver.org/).

goldpan was the folder `python/` of [NSDF-Data](https://github.com/villano-lab/NSDF-Data) until 2026-11-05. Its history up to then is kept in this repository, and the changes of the releases made there (0.2.0 and 0.3.0) are in the `CHANGELOG.md` of NSDF-Data, on the lines that say `goldpan X.Y.Z`.

## [Unreleased]

### Added

- `goldpan.testing.make_events(series, dump, event)`: a small made-up `Events` for tests, for example to try `adapters.rq.attach`.
- A column given to an `RQData` as a list or tuple becomes an array (`attach` used to fail on one).
- `midas_scdms`, a name for the `midas` adapter that says what it reads (SuperCDMS MIDAS files): as a module, as `format=`, and as a table of a registry record. `midas` keeps working.
- Guide *Writing a registry*. The guide *Writing an adapter* was revised after a read-through.
- Dataset definitions (format 9): `[dataset] root_layout` names the trees and keys of the ROOT output (as `[rq.layout]` does for reading), and a top-level `[groups]` table lets a step name a group of channels as its `channels` (`channels = "C*"`). Without them nothing changes; `goldsluice` passes the layout to the ROOT writer.
- **One structure for RQs, `goldpan.data.RQData`** (flat numpy columns, one row per event, the key `series`, `dump`, `event` first), whatever the source. `rq_root.read` returns it (it returned an Awkward table), and so do the new `parquet.read_rq` (quantities only, only the columns asked for, no traces) and `rqdata.load`, which now reads goldsluice's Parquet output too (a `files` pattern ending in `.parquet`, `format = "root"|"parquet"` under `[rq]` or in the call) with the same cache and groups. `load(series, rqs, definition="x.dataset.toml")` reads the output of a dataset definition, and adds its run metadata. `RQData` has `rows_of(events)`, `select(events)`, `take`, `concatenate` and `with_metadata`; `adapters.rq.attach(events, rq)` takes it (matching by a numpy join, not a Python dictionary: fast for millions of events).
- `@goldpan.analysis.cut(needs=[...])` marks a cut of an analysis; `Analysis.list_cuts()` lists the marked cuts with what they do and need, and `Analysis.needs(...)` gives the quantities to load for them.
- Channel groups: shorthands ending in `*` for lists of channels, as many as you like (`[groups]` of `analysis.toml`, or `groups=` of `rqdata.load`).
- `goldpan.rq_cuts.log_ratios(rqs, channels, max_scale=1.0)`; `phonon_log_ratios` is the same with `max` in microamps, as before.
- `all_files` under `[rq]` of `analysis.toml`, for series stored as several files (dumps): `rqdata.load` then reads every one, without `all_files=True` in each call.
- Guides *Start an analysis repository*, *Make a dataset* and *Write and test a cut*, with a copyable example analysis of invented data in `examples/analysis-template` that the tests run.
- **Analysis repositories** (`goldpan.analysis`). What belongs to one analysis (named datasets, cut functions, detector registry, where its RQ files are and its channel groups) lives in a folder of its own, described by `analysis.toml`; `analysis.load(folder)` or the variable `GOLDPAN_ANALYSIS` reads it. `datasets.json` has the format of the collaboration's `rqdata`, so existing series lists work as they are. `rqdata.load` takes `analysis=` and then accepts a dataset name. `GOLDPAN_ANALYSIS` also supplies the `registry/` inside it to `registry.load`. Nothing existing changes without these.

### Changed

- **`Events.quantities` is an `RQData`** (flat columns, read-only), the one structure for RQs: `quantities["CA_adc_max"]`, not `quantities["CA"]["adc_max"]`. `with_quantities` still accepts a record per channel and flattens it to those names. Code that used Awkward methods on the quantities (`.to_list()`, `ak.fields`) uses numpy (`.tolist()`, `list(quantities)`).
- **Parquet file format 2:** one flat column per quantity (it was one nested column per channel). Format 1 files are still read, as `<channel>_<quantity>`; goldpan 0.3 cannot read format 2.

- **`Dataset.processed()` is deprecated** (it warns): use `rqdata.load(series, rqs, definition=path)`, which gives an `RQData` and adds the run metadata. It will be removed in a later release. `Dataset.read()` is unchanged.
- **`rq_root.read` and `iter_chunks` return an `RQData`**, not an Awkward table: `table["CAmax"]` is a numpy array (`.tolist()`, not `.to_list()`), `table.n_events` is the number of events, `table.take(slice(0, 5))` selects rows.

- **Breaking: the names inside RQ ROOT files are neutral by default** and can be set. `rq_root` (`read`, `write` and the others) and `rqdata.load` expect `rq/events` and `rq/det<N>` with the branches `series`, `dump`, `event`. For files with the names used before (`rqDir/eventTree`, `rqDir/zip<N>`, `SeriesNumber`, `DumpNumber`, `EventNumber`), including those `goldsluice` wrote as `output_format = "root"`, give `layout=` or `[rq.layout]`: `{"directory": "rqDir", "event_tree": "eventTree", "detector_tree": "zip{n}", "series": "SeriesNumber", "dump": "DumpNumber", "event": "EventNumber"}`.
- **Breaking: no channel group is built in.** `P*` stood for the twelve Z7 phonon channels in `rqdata.load` unless `phonon_channels=` was given; now declare it (`groups={"P*": goldpan.rqdata.PHONON_CHANNELS}` or in `[groups]`). Without it `P*max` is an ordinary wildcard and also matches branches such as a total channel. `phonon_channels=` still works as the older spelling of that group.
- **A series may have any simple name** (letters, digits, `_`, `-`, `+`, `.`); `goldpan.rqdata` and `make_dataset` no longer demand the SuperCDMS form `24260424_145101`. An analysis can demand a form with `series_pattern` in `analysis.toml`. One change of behaviour: `rqdata.load` of a **single** name with no file now raises `ValueError` instead of returning empty arrays (a list or a CSV still skips what it does not find).
- **There is one registry per analysis** (task 70 of NSDF-Data). `goldpan.registry.load` takes exactly one folder: two folders are a `ValueError`, `GOLDPAN_REGISTRY` names one folder (it no longer adds to the folders given, and a list separated like `PATH` is refused), and a folder given that differs from the one the variable names is refused too. The dataset definition's `[dataset] registry` is one folder (`registry = "../goldreg-R76"`; a list of one still works, a list of several is an error), and `FORMAT_VERSION` of the dataset definition is 8. A detector that two analyses share is copied into the second registry (its `evidence` says where from). The registries of the Run 76 and Z7 analyses are `goldreg-R76` and `goldreg-Z7`. Breaking for a definition or a script that names two registry folders: give one, with the records copied into it.

## [0.3.4] - 2026-11-06

The code is the code of 0.3.3 (only a docstring changed). This release publishes the guide pages of the documentation.

### Changed

- The guide *Writing an adapter* is a page of this documentation (`docs/guides/writing-an-adapter.md`); it was a quick-sheet of NSDF-Data. The batch-mode guide is in the goldsluice documentation.

## [0.3.3] - 2026-11-05

No change to the code: the package is the code of 0.3.2. This release carries the new documentation address in its metadata.

### Added

- The documentation of goldpan (Sphinx, `docs/`): how the pieces fit, guides, and the reference read from the docstrings, at https://villano-lab.github.io/goldpan/. A workflow builds it with warnings as errors for every pull request that touches `docs/`, `src/` or `pyproject.toml`, and deploys it to GitHub Pages when a release reaches `main` (or when run by hand). It replaces the pages `docs/api/` that NSDF-Data built from this package. The *Documentation* link of the package on PyPI points here from 0.3.3 (the releases before it keep the old NSDF-Data address, where a page now says the documentation moved).

## [0.3.2] - 2026-11-05

The environment check keeps working when goldpan is installed from PyPI (NSDF-Data pins it there from now on); no other function changed.

### Changed

- `check_environment` finds the `requirements.txt` of NSDF-Data by looking in the current folder and each folder above it (then above the module), so it works from a notebook, from `python -m check_environment` in the NSDF-Data folder, and when goldpan is installed from PyPI and no longer sits in the checkout. A file only counts if it names `nsdf-dark-matter`. New: `find_requirements()`, `--requirements FILE`, and `goldpan[extras]==X` lines are read by the package name.
- The test that wrote every `*.dataset.toml` of NSDF-Data back as the same definition looked for `goldsluice/examples` and `data_analysis` above this repository; it belongs to NSDF-Data and moved there.

## [0.3.1] - 2026-11-05

The first release made from this repository. The code is the same as 0.3.0 (the wheel was compared file by file with the one on PyPI: the same 34 files, the same contents); what changes is where goldpan lives and how it is published. `pip install goldpan` is unchanged.

### Added

- The tags `v0.2.0` and `v0.3.0` (the releases `goldpan-v0.2.0` and `goldpan-v0.3.0` of NSDF-Data, on the same commits of the kept history) and a GitHub Release for each.
- `LICENSE`, `CONTRIBUTING.md`, `AGENTS.md`, CI on Linux, Windows and macOS, and the publish workflow (`.github/workflows/publish-goldpan.yml`, `tools/check_release.py`): a tag `vX.Y.Z` builds the wheel and the source archive, tests the wheel in a clean environment and, after the maintainer approves the `pypi` environment, uploads with a trusted publisher.

### Changed

- goldpan is a repository of its own, `villano-lab/goldpan`, with the history of `python/`. The code is in `src/` (the package `goldpan` and the flat aliases `pulse_*.py`). Nothing in the package changed: the wheel has the same contents as 0.3.0.
- The tests of the tools, the notes, the registry data and the guides of NSDF-Data stay there (`tests/` of NSDF-Data); the tests of the library are in `tests/` here.

## [0.3.0] - 2026-11-04

The last release made from NSDF-Data. Dataset definition format 7 (a step can name its `sources`, steps build on each other, run metadata is joined at read time), `dataset.dump`, `registry.add_record`, `runmeta`, `rqdata` with `all_files=True`, and the 500-sample Run 76 readout. Details: the `goldpan 0.3.0` line of `CHANGELOG.md` in NSDF-Data, release 0.11.0.
