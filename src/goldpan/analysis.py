"""An analysis repository: the folder that holds what belongs to *one* analysis and must not be in this library, namely its
named datasets (lists of series), its cuts, its detector registry and the facts needed to find and read its RQ files.

**This module is the mechanism only.** `goldpan` holds general machinery; a detector, channel, RQ or series name, and a tuned
number, live in the analysis repository, which is versioned by itself and may be private. Use it so::

    from goldpan import analysis, rqdata

    a = analysis.load("~/my-analysis")          # or analysis.load() with the environment variable GOLDPAN_ANALYSIS
    data = rqdata.load("quiet", ["P*max", "P*std"], analysis=a)
    keep = a.cuts.quiet_randoms(data)

**The folder.** Only `analysis.toml` is required::

    analysis.toml          what this analysis is (below)
    datasets.json, *.csv   named series lists
    registry/              readouts and detectors (see `goldpan.registry`)
    cuts/  (or cuts.py)    cut functions, with their tuned numbers and where each number came from

`analysis.toml`::

    format_version = 1
    name = "my-analysis"
    requires_goldpan = ">=0.4"                  # optional: an older goldpan warns
    series_pattern = '\\d{8}_\\d{4,6}'            # optional: what a series name of this experiment looks like

    [rq]                                        # optional, and so is every key of it
    files = "/data/*_{series}.root"             # see goldpan.rqdata.find_file
    detector = 1                                # the N of the zip<N> tree
    phonon_channels = ["PA", "PB"]              # what P* stands for
    all_files = false                           # true if a series is several files (dumps): read every match

    [cuts]
    module = "cuts"                             # the folder or .py file of the cut functions; "cuts" if there is one

`series_pattern` is a regular expression that a series name must fit as a whole; with it, a mistyped name is caught. Without it
any simple name is a series (`goldpan.rqdata.SERIES_NAME`). Unknown keys are errors. For `files` and `detector`, what is given in the call wins over the environment (`GOLDPAN_RQ_FILES`,
`GOLDPAN_RQ_DETECTOR`), which wins over `analysis.toml`.

**Datasets.** `datasets.json` maps a name to `{"csv": ..., "description": ..., "created": ...}`, the CSV path relative to the
folder; the CSV has a `series` column and lines starting with `#` are comments. This is the format of the collaboration's
`rqdata`, so existing lists work as they are. Once a result uses a dataset, do not change it: make a new name.

**Cuts.** `a.cuts` is the module of the folder, loaded from it directly, with no change of `sys.path` or `PYTHONPATH`. A cut is
a plain function: data in, one boolean per event out (True = keep). Loading it **runs the code of that folder**, so only point
`goldpan` at a repository you trust.
"""
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import sys
import time
import tomllib
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from . import registry as _registry
from .status import DONE, status

ENV_VAR = "GOLDPAN_ANALYSIS"
MANIFEST = "analysis.toml"
DATASETS_FILE = "datasets.json"
REGISTRY_DIR = "registry"
FORMAT_VERSION = 1
DATASET_NAME = re.compile(r"^[A-Za-z0-9_+-]+$")


@dataclass(frozen=True)
class RQSettings:
    """The `[rq]` table of `analysis.toml`; `None` for what it does not say."""
    files: Optional[str] = None
    detector: Optional[int] = None
    phonon_channels: Optional[tuple] = None
    all_files: Optional[bool] = None


@dataclass(frozen=True)
class DatasetEntry:
    """One named dataset: the CSV that lists its series, and what `datasets.json` says about it."""
    name: str
    csv: Path
    description: str = ""
    created: str = ""


def _unknown(where: str, table, allowed: set) -> None:
    if not isinstance(table, dict):
        raise ValueError(f"{where}: must be a table")
    extra = sorted(set(table) - allowed)
    if extra:
        raise ValueError(f"{where}: unknown key(s) {extra}; allowed: {sorted(allowed)}")


def _version(text: str) -> tuple:
    numbers = re.match(r"\d+(?:\.\d+)*", text)
    parts = [int(n) for n in numbers.group().split(".")] if numbers else []
    return tuple(parts + [0] * (3 - len(parts)))


def _check_requires(where: str, requires) -> None:
    if requires is None:
        return
    match = re.fullmatch(r"\s*>=\s*(\d+(?:\.\d+)*)\s*", requires) if isinstance(requires, str) else None
    if not match:
        raise ValueError(f"{where}: requires_goldpan must be like \">=0.4\", not {requires!r}")
    try:
        installed = importlib.metadata.version("goldpan")
    except importlib.metadata.PackageNotFoundError:
        return
    if _version(installed) < _version(match.group(1)):
        warnings.warn(f"{where}: needs goldpan {requires.strip()}, and {installed} is installed", stacklevel=4)


def _rq_settings(where: str, table) -> RQSettings:
    _unknown(f"{where} [rq]", table, {"files", "detector", "phonon_channels", "all_files"})
    files, detector, channels = table.get("files"), table.get("detector"), table.get("phonon_channels")
    if files is not None and not (isinstance(files, str) and "{series}" in files):
        raise ValueError(f"{where} [rq]: files must be a pattern with {{series}} in it, not {files!r}")
    if detector is not None and not (isinstance(detector, int) and not isinstance(detector, bool)):
        raise ValueError(f"{where} [rq]: detector must be the whole number N of the zip<N> tree, not {detector!r}")
    if channels is not None and not (isinstance(channels, list) and channels and all(isinstance(c, str) for c in channels)):
        raise ValueError(f"{where} [rq]: phonon_channels must be a list of channel names")
    all_files = table.get("all_files")
    if all_files is not None and not isinstance(all_files, bool):
        raise ValueError(f"{where} [rq]: all_files must be true or false, not {all_files!r}")
    return RQSettings(files, detector, None if channels is None else tuple(channels), all_files)


class Analysis:
    """One analysis repository, as read by `load`: `.folder`, `.name`, `.series_pattern`, `.rq`, `.registry`, `.cuts` and the datasets."""

    def __init__(self, folder: Path, name: str, rq: RQSettings, cuts_module: Optional[str], series_pattern: Optional[str] = None):
        self.folder, self.name, self.rq, self.series_pattern = folder, name, rq, series_pattern
        self._cuts_name, self._cuts, self._registry = cuts_module, None, None

    def __repr__(self) -> str:
        return f"Analysis({self.name!r}, {str(self.folder)!r})"

    # ---- registry and cuts ----

    @property
    def registry(self):
        """The `goldpan.registry.Registry` of the folder `registry/`; empty if there is none."""
        if self._registry is None:
            folder = self.folder / REGISTRY_DIR
            self._registry = _registry.load(folder, use_environment=False) if folder.is_dir() else _registry.Registry([])
        return self._registry

    @property
    def cuts(self):
        """The module of cut functions of this analysis, loaded on first use. `ValueError` if there is none."""
        if self._cuts is None:
            name = self._cuts_name or "cuts"
            package, single = self.folder / name / "__init__.py", self.folder / f"{name}.py"
            path = package if package.is_file() else single
            if not path.is_file():
                raise ValueError(f"{self.folder} has no cuts: neither {name}/__init__.py nor {name}.py")
            unique = f"goldpan_cuts_{hashlib.sha1(str(path).encode()).hexdigest()[:10]}"     # two analyses never collide
            spec = importlib.util.spec_from_file_location(unique, path,
                                                          submodule_search_locations=[str(path.parent)] if path == package else None)
            module = importlib.util.module_from_spec(spec)
            sys.modules[unique] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                del sys.modules[unique]
                raise
            self._cuts = module
        return self._cuts

    # ---- datasets ----

    def _entries(self) -> dict:
        path = self.folder / DATASETS_FILE
        if not path.is_file():
            return {}
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}: not valid JSON: {e}") from None
        if not (isinstance(entries, dict) and all(isinstance(e, dict) and isinstance(e.get("csv"), str) for e in entries.values())):
            raise ValueError(f"{path}: must map each dataset name to a table with a \"csv\" path")
        return entries

    def _write_entries(self, entries: dict) -> None:
        text = json.dumps(dict(sorted(entries.items())), indent=1) + "\n"
        tmp = self.folder / f"{DATASETS_FILE}.{os.getpid()}.tmp"                           # write, then rename
        tmp.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp, self.folder / DATASETS_FILE)

    def datasets(self) -> dict:
        """The named datasets, name -> `DatasetEntry`, in name order."""
        return {n: DatasetEntry(n, self.folder / e["csv"], e.get("description", ""), e.get("created", ""))
                for n, e in sorted(self._entries().items())}

    def dataset(self, name: str) -> Path:
        """The CSV of the dataset `name`; `KeyError` that lists the names there are."""
        entries = self.datasets()
        if name not in entries:
            raise KeyError(f"no dataset {name!r} in {self.name} (datasets: {sorted(entries)})")
        return entries[name].csv

    def make_dataset(self, name: str, csv_path, description: str = "", overwrite: bool = False) -> DatasetEntry:
        """Register the CSV `csv_path` (a `series` column) as the dataset `name` in `datasets.json`. The CSV must be inside the
        analysis folder, so that the dataset works from any clone. A name that exists is refused unless `overwrite`."""
        from .rqdata import series_list
        if not DATASET_NAME.match(name):
            raise ValueError(f"use letters, digits, _, + or - in dataset names, not {name!r}")
        if self.series_pattern and re.fullmatch(self.series_pattern, name):
            raise ValueError(f"{name!r} looks like a series name, not a dataset name")
        entries = self._entries()
        if name in entries and not overwrite:
            raise ValueError(f"dataset {name!r} already exists; use overwrite=True to replace it")
        path = Path(csv_path).expanduser()
        path = (path if path.is_absolute() or path.is_file() else self.folder / path).resolve()
        if not path.is_relative_to(self.folder):
            raise ValueError(f"{path} is outside the analysis folder {self.folder}: put the CSV in it")
        series = series_list(path)
        if not series:
            raise ValueError(f"{path} lists no series")
        if name in series:
            raise ValueError(f"{name!r} is a series name in {path.name}: give the dataset another name")
        series_list(series, self.series_pattern)                       # every name is checked
        entries[name] = {"csv": path.relative_to(self.folder).as_posix(), "description": description,
                         "created": time.strftime("%Y-%m-%d")}
        self._write_entries(entries)
        return self.datasets()[name]

    def remove_dataset(self, name: str) -> None:
        """Remove the dataset `name` from `datasets.json` (its CSV stays)."""
        entries = self._entries()
        if name not in entries:
            raise KeyError(f"no dataset {name!r} in {self.name} (datasets: {sorted(entries)})")
        del entries[name]
        self._write_entries(entries)


@status(DONE)
def load(folder=None) -> Analysis:
    """The `Analysis` of `folder`, or else of the folder the environment variable `GOLDPAN_ANALYSIS` names. `ValueError` if there
    is neither, if the folder has no `analysis.toml` or the file is not valid, and if the folder given is not the one the variable
    names (one analysis at a time)."""
    env = os.environ.get(ENV_VAR, "").strip()
    if folder is None:
        if not env:
            raise ValueError(f"say which analysis: load(\"<folder>\") or the environment variable {ENV_VAR}")
        folder = env
    elif env and Path(folder).expanduser().resolve() != Path(env).expanduser().resolve():
        raise ValueError(f"two analyses: the folder given ({str(folder)!r}) is not the one {ENV_VAR} names ({env!r}); "
                         f"unset {ENV_VAR} or give the same folder")
    folder = Path(folder).expanduser().resolve()
    manifest = folder / MANIFEST
    if not manifest.is_file():
        raise ValueError(f"{folder} is not an analysis repository: it has no {MANIFEST}")
    try:
        table = tomllib.loads(manifest.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"{manifest}: not valid TOML: {e}") from None
    where = str(manifest)
    _unknown(where, table, {"format_version", "name", "requires_goldpan", "series_pattern", "rq", "cuts"})
    if table.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{where}: format_version must be {FORMAT_VERSION}, not {table.get('format_version')!r}")
    name = table.get("name")
    if not (isinstance(name, str) and name.strip()):
        raise ValueError(f"{where}: needs a name")
    _check_requires(where, table.get("requires_goldpan"))
    series_pattern = table.get("series_pattern")
    if series_pattern is not None:
        try:
            re.compile(series_pattern)
        except (re.error, TypeError):
            raise ValueError(f"{where}: series_pattern must be a regular expression, not {series_pattern!r}") from None
    cuts = table.get("cuts", {})
    _unknown(f"{where} [cuts]", cuts, {"module"})
    module = cuts.get("module")
    if module is not None and not (isinstance(module, str) and module.isidentifier()):
        raise ValueError(f"{where} [cuts]: module must be the name of a folder or .py file in the analysis folder, not {module!r}")
    return Analysis(folder, name, _rq_settings(where, table.get("rq", {})), module, series_pattern)
