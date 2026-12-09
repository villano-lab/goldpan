"""An analysis repository: the folder that holds what belongs to *one* analysis and must not be in this library, namely its
named datasets (lists of series), its cuts, its detector registry and the facts needed to find and read its RQ files.

**This module is the mechanism only.** `goldpan` holds general machinery; a detector, channel, RQ or series name, and a tuned
number, live in the analysis repository, which is versioned by itself and may be private. Use it so::

    from goldpan import analysis, rqdata

    a = analysis.load("~/my-analysis")          # or analysis.load() with the environment variable GOLDPAN_ANALYSIS
    data = rqdata.load("quiet_week", a.needs("quiet_randoms"), analysis=a)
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
    detector = 1                                # the N of the detector tree
    all_files = false                           # true if a series is several files (dumps): read every match
    format = "root"                             # "root" or "parquet" (goldsluice output); the ending of `files` is the default

    [rq.layout]                                 # optional: the names in your files, where they differ from the defaults
    directory = "rq"                            # see goldpan.adapters.rq_root.Layout

    [groups]                                    # optional: shorthands ending in *, as many as you like
    "C*" = ["CA", "CB"]                         # C*max then means CAmax and CBmax

    [cuts]
    module = "cuts"                             # the folder or .py file of the cut functions; "cuts" if there is one

`series_pattern` is a regular expression that a series name must fit as a whole; with it, a mistyped name is caught. Without it
any simple name is a series (`goldpan.rqdata.SERIES_NAME`). Unknown keys are errors. For `files` and `detector`, what is given in the call wins over the environment (`GOLDPAN_RQ_FILES`,
`GOLDPAN_RQ_DETECTOR`), which wins over `analysis.toml`.

**Datasets.** `datasets.json` maps a name to `{"csv": ..., "description": ..., "created": ...}`, the CSV path relative to the
folder; the CSV has a `series` column and lines starting with `#` are comments. This is the format of the collaboration's
`rqdata`, so existing lists work as they are. Once a result uses a dataset, do not change it: make a new name.

**Cuts.** `a.cuts` is the module of the folder, loaded from it directly, with no change of `sys.path` or `PYTHONPATH`. A cut is
a plain function: data in, one boolean per event out (True = keep). Mark it with `cut`, saying what it needs::

    from goldpan.analysis import cut

    @cut(needs=["C*max", "C*std"])
    def quiet(data):
        ...                                     # its docstring says what is kept

`a.list_cuts()` then lists the marked cuts and `a.needs("quiet")` gives the quantities to load. Loading the cuts **runs the code
of that folder**, so only point `goldpan` at a repository you trust.
"""
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import re
import sys
import time
import tomllib
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from . import registry as _registry
from .adapters.rq_root import Layout, as_layout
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
    all_files: Optional[bool] = None
    layout: Optional[Layout] = None
    format: Optional[str] = None
    """`"root"` or `"parquet"`: the format of the RQ files (`None`: the ending of `files` says)."""


@dataclass(frozen=True)
class DatasetEntry:
    """One named dataset: the CSV that lists its series, and what `datasets.json` says about it."""
    name: str
    csv: Path
    description: str = ""
    created: str = ""


@dataclass(frozen=True)
class CutInfo:
    """One marked cut: its name, the first line of its docstring, the quantities it needs and the function."""
    name: str
    summary: str
    needs: tuple
    function: Callable


class CutList(list):
    """A list of `CutInfo`, one per cut of an analysis; printed, one line per cut."""

    def __repr__(self) -> str:
        if not self:
            return "no cuts are marked with @cut"
        width = max(len(c.name) for c in self)
        return "\n".join(f"{c.name:<{width}}  {c.summary}  [needs: {', '.join(c.needs) or 'nothing'}]" for c in self)


@status(DONE)
def cut(*, needs):
    """Mark a function as a cut: `@cut(needs=["C*max", "C*std"])`, the quantities (group shorthands allowed) it reads."""
    if isinstance(needs, str) or not all(isinstance(n, str) and n for n in needs):
        raise TypeError(f"needs is a list of quantity names, not {needs!r}")

    def mark(function):
        function.goldpan_needs = tuple(needs)
        return function
    return mark


def _groups(where: str, table) -> dict:
    if not isinstance(table, dict):
        raise ValueError(f"{where} [groups]: must be a table")
    for name, channels in table.items():
        if not (name.endswith("*") and len(name) > 1):
            raise ValueError(f"{where} [groups]: a group is a name ending in *, like \"C*\", not {name!r}")
        if not (isinstance(channels, list) and channels and all(isinstance(c, str) and c for c in channels)):
            raise ValueError(f"{where} [groups]: {name!r} must be a list of channel names")
    return {name: tuple(channels) for name, channels in table.items()}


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
    if isinstance(table, dict) and "phonon_channels" in table:
        raise ValueError(f"{where} [rq]: phonon_channels is now a group: write a [groups] table with \"P*\" = [...]")
    _unknown(f"{where} [rq]", table, {"files", "detector", "all_files", "layout", "format"})
    files, detector = table.get("files"), table.get("detector")
    if files is not None and not (isinstance(files, str) and "{series}" in files):
        raise ValueError(f"{where} [rq]: files must be a pattern with {{series}} in it, not {files!r}")
    if detector is not None and not (isinstance(detector, int) and not isinstance(detector, bool)):
        raise ValueError(f"{where} [rq]: detector must be the whole number N of the detector tree, not {detector!r}")
    all_files = table.get("all_files")
    if all_files is not None and not isinstance(all_files, bool):
        raise ValueError(f"{where} [rq]: all_files must be true or false, not {all_files!r}")
    layout = table.get("layout")
    if layout is not None:
        if not isinstance(layout, dict):
            raise ValueError(f"{where} [rq.layout]: must be a table")
        try:
            layout = as_layout(layout)
        except ValueError as e:
            raise ValueError(f"{where} [rq.layout]: {e}") from None
    fmt = table.get("format")
    if fmt is not None and fmt not in ("root", "parquet"):
        raise ValueError(f"{where} [rq]: format must be \"root\" or \"parquet\", not {fmt!r}")
    return RQSettings(files, detector, all_files, layout, fmt)


class Analysis:
    """One analysis repository, as read by `load`: `.folder`, `.name`, `.series_pattern`, `.rq`, `.groups`, `.registry`, `.cuts` and the datasets."""

    def __init__(self, folder: Path, name: str, rq: RQSettings, cuts_module: Optional[str], series_pattern: Optional[str] = None,
                 groups: Optional[dict] = None):
        self.folder, self.name, self.rq, self.series_pattern = folder, name, rq, series_pattern
        self.groups = dict(groups or {})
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

    def list_cuts(self) -> CutList:
        """The functions of the cuts module marked with `goldpan.analysis.cut`, by name; printing the result gives one line each."""
        return CutList(CutInfo(name, (inspect.getdoc(f) or "").split("\n")[0], f.goldpan_needs, f)
                       for name, f in sorted(vars(self.cuts).items())
                       if not name.startswith("_") and callable(f) and hasattr(f, "goldpan_needs"))

    def needs(self, *names: str) -> list:
        """The quantities the named cuts need (all marked cuts if none is named), each once: what to give `rqdata.load`."""
        cuts = {c.name: c for c in self.list_cuts()}
        unknown = [n for n in names if n not in cuts]
        if unknown:
            raise KeyError(f"no cut {unknown} marked with @cut in {self.name} (cuts: {sorted(cuts)})")
        return list(dict.fromkeys(q for n in (names or cuts) for q in cuts[n].needs))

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
    _unknown(where, table, {"format_version", "name", "requires_goldpan", "series_pattern", "rq", "groups", "cuts"})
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
    return Analysis(folder, name, _rq_settings(where, table.get("rq", {})), module, series_pattern,
                    _groups(where, table.get("groups", {})))
