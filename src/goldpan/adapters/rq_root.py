"""The ROOT RQ adapter: processed quantities (RQs) in ROOT files, read with uproot; and `write`, which puts processed quantities
into the same layout.

The RQs of a series are in a ROOT file with a directory holding an event tree (event-level quantities) and one tree per detector
(its quantities, number `N`), row-aligned. The **names** are a `Layout`: by default `rq/events` and `rq/det<N>`, with the key
branches `series`, `dump` and `event`. Files written under other names are read by saying so, in `layout=` or in `[rq.layout]` of
an analysis repository (`goldpan.analysis`)::

    table = rq_root.read(path, detector=7, layout={"directory": "myDir", "detector_tree": "unit{n}", "event": "EventID"})

This adapter returns them as a **table of quantities**: an Awkward Array with one
record per event whose first fields are the event key (`series`, `dump`, `event`, as in `goldpan.data.KEY_COLUMNS`) followed by the
RQs, so that `goldpan.adapters.rq.attach` can add them to an `Events` of the same events::

    from goldpan.adapters import rq_root, rq
    table = rq_root.read("24260424_145101.root", detector=7, branches=["trigger_type", "CA*"])
    events = rq.attach(events, table)

* The detector number is never assumed: pass `detector=`.
* `branches` limits what is read; names may use `*` and `?` (`"C*max"`). `None` reads everything. A branch that the file does
  not have is **filled with NaN** (a series without a channel's RQs is not an error), listed in `meta`-less form by `missing()`.
* The key comes from the file: the dump branch becomes the label `F<dump:04d>` (`3` is `"F0003"`), the event branch is `event`, and
  `series` is `series=` or, by default, the series name found in the file name (`\\d{8}_\\d{4,6}`).
* Values are returned as stored (including a fill value such as -999999 where a detector was not read out).
* `path` may be one file, a list of files or a folder of `.root` files; their events follow one after another.

Needs `uproot` (`pip install uproot`, in `requirements.txt`).

Writing (`write`): a channel's quantities become branches `<channel>_<quantity>` (`Side2pC_adc_max`) in the detector tree, which
is row-aligned with the event tree (series, dump and event numbers), every branch a `double`. `read` reads the files back.

The trigger type of an event (the quantity `trigger_type`, a text such as `Physics`) goes into the event tree as the **number** `TRIGGER_CODES`
gives it, because a branch is a number: `Unknown` is 0 and the names of the DAQ's trigger types keep their numbers (`Physics` is 1,
`BeginOfRunRandom` 2, ...). The table is also stored in every file as the string `infoDir/trigger_types` (JSON, name to number), and a
label that is not in it is an error, never a guess. `read` returns the number; the labels are only recorded, not interpreted.

**Where the files go is not decided here.** `write(events, path)` writes exactly where it is told and does not check that the folder is outside a Git repository: that guard, and the single output root (`GOLDSLUICE_OUTPUT`, see `goldpan.dataset`), belong to batch mode (`goldsluice run`, `goldsluice.batch.check_output_location`). Called by hand, keep the output outside the repository yourself.
"""
import fnmatch
import json
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Iterator, Optional

import awkward as ak
import numpy as np

from ..data import KEY_COLUMNS, Events
from ..status import DONE, status

REVISION = 1
"""Raised by one when a change of this reader changes what it returns for the same file (a fix), so that `goldsluice run` redoes the outputs
made with the old one (`goldpan.adapters.revision`). Not for a change that leaves the results alone."""

TRIGGER_TYPE = "trigger_type"


def _trigger_codes() -> dict:
    """`{label: number}`: `Unknown` is 0 (the label of a Run 76 dump's `.csv`), the others keep the numbers of the DAQ (`adapters.midas`)."""
    from .midas import TRIGGER_TYPES
    return {"Unknown": 0, **{name: number for number, name in TRIGGER_TYPES.items()}}


TRIGGER_CODES = _trigger_codes()
"""The number that `write` gives each trigger type label in the event tree (and stores as `infoDir/trigger_types`)."""
SERIES_NAME = re.compile(r"\d{8}_\d{4,6}")


@dataclass(frozen=True)
class Layout:
    """The names inside an RQ file. `detector_tree` has `{n}` where the detector number goes; `series`, `dump` and `event` are the
    key branches of the event tree."""
    directory: str = "rq"
    event_tree: str = "events"
    detector_tree: str = "det{n}"
    series: str = "series"
    dump: str = "dump"
    event: str = "event"

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not (isinstance(value, str) and value):
                raise ValueError(f"layout: {name} must be a name, not {value!r}")
        if "{n}" not in self.detector_tree:
            raise ValueError(f"layout: detector_tree needs {{n}} for the detector number, got {self.detector_tree!r}")

    def tree(self, detector: int) -> str:
        """The name of the tree of detector number `detector`."""
        return self.detector_tree.replace("{n}", str(int(detector)))


def as_layout(layout) -> Layout:
    """`None` (the defaults), a `Layout`, or a mapping of the names that differ from the defaults."""
    if layout is None:
        return Layout()
    if isinstance(layout, Layout):
        return layout
    allowed = [f.name for f in fields(Layout)]
    extra = sorted(set(layout) - set(allowed))
    if extra:
        raise ValueError(f"layout: unknown key(s) {extra}; allowed: {allowed}")
    return Layout(**layout)


def _uproot():
    try:
        import uproot
    except ImportError as e:
        raise ImportError("goldpan.adapters.rq_root needs uproot: pip install uproot") from e
    return uproot


def _files(path) -> list:
    if isinstance(path, (list, tuple)):
        files = [Path(p) for p in path]
    else:
        p = Path(path)
        files = sorted(p.glob("*.root")) if p.is_dir() else [p]
    if not files:
        raise FileNotFoundError(f"no .root files in {path}")
    return files


def _trees(f, detector: int, layout: Layout):
    names = (f"{layout.directory}/{layout.event_tree}", f"{layout.directory}/{layout.tree(detector)}")
    try:
        return f[names[0]], f[names[1]]
    except KeyError:
        raise KeyError(f"{f.file_path} has no {names[0]} and {names[1]}; it holds {f.keys(cycle=False)}. If the names differ, give "
                       f"them in layout= or [rq.layout] of analysis.toml") from None


def _branch_names(tree) -> list:
    return list(tree.keys())


def _wanted(branches, event_names, zip_names):
    """(names in the event tree, names in the detector tree, names in neither) for the requested branches."""
    if branches is None:
        return list(event_names), [n for n in zip_names if n not in event_names], []
    from_event, from_zip, missing = [], [], []
    for pattern in branches:
        if any(c in pattern for c in "*?["):
            hits = [n for n in event_names if fnmatch.fnmatchcase(n, pattern)] + \
                   [n for n in zip_names if fnmatch.fnmatchcase(n, pattern) and n not in event_names]
            if not hits:
                missing.append(pattern)
            for n in hits:
                (from_event if n in event_names else from_zip).append(n)
        elif pattern in event_names:
            from_event.append(pattern)
        elif pattern in zip_names:
            from_zip.append(pattern)
        else:
            missing.append(pattern)
    return from_event, from_zip, missing


def _series_of(file: Path, series: Optional[str]) -> str:
    if series is not None:
        return series
    m = SERIES_NAME.search(file.name)
    if not m:
        raise ValueError(f"cannot find a series name (like 24260424_145101) in {file.name}; pass series=")
    return m.group(0)


def _read_file(file: Path, detector: int, branches, series, layout: Layout, start=None, stop=None) -> ak.Array:
    uproot = _uproot()
    with uproot.open(file) as f:
        event_tree, detector_tree = _trees(f, detector, layout)
        n_total = event_tree.num_entries
        lo = 0 if start is None else start
        hi = n_total if stop is None else min(stop, n_total)
        from_event, from_detector, missing = _wanted(branches, _branch_names(event_tree), _branch_names(detector_tree))
        keys = event_tree.arrays([layout.dump, layout.event], entry_start=lo, entry_stop=hi, library="np")
        n = hi - lo
        columns = {"series": np.full(n, _series_of(file, series)),
                   "dump": np.array([f"F{int(d):04d}" for d in keys[layout.dump]], dtype=object),
                   "event": keys[layout.event].astype(np.int64)}
        for tree, names in ((event_tree, from_event), (detector_tree, from_detector)):
            if names:
                data = tree.arrays(names, entry_start=lo, entry_stop=hi, library="np")
                for name in names:
                    if name not in columns:
                        columns[name] = data[name]
        for name in missing:
            if not any(c in name for c in "*?["):
                columns[name] = np.full(n, np.nan)
    return ak.Array({k: (ak.Array(v.tolist()) if v.dtype == object else v) for k, v in columns.items()})


@status(DONE)
def read(path, *, detector: int, branches=None, series: Optional[str] = None, layout=None) -> ak.Array:
    """The RQs of `path` (a file, a list of files or a folder of `.root` files) as a table of quantities, one record per event.

    `detector` is the number of the detector tree to read (required). `layout`: the names in the file (`Layout`, or a mapping). `branches`: names (with `*`/`?` wildcards) to read, `None`
    for all; a name that no tree has is filled with NaN. The first fields are `series`, `dump`, `event`."""
    layout = as_layout(layout)
    parts = [_read_file(f, detector, branches, series, layout) for f in _files(path)]
    return parts[0] if len(parts) == 1 else ak.concatenate(parts)


@status(DONE)
def iter_chunks(path, *, chunk: int = 256, detector: int, branches=None, series: Optional[str] = None,
                layout=None) -> Iterator[ak.Array]:
    """Yield the table of `read` in pieces of at most `chunk` events, file by file, without reading a file at once."""
    uproot = _uproot()
    layout = as_layout(layout)
    for file in _files(path):
        with uproot.open(file) as f:
            n = _trees(f, detector, layout)[0].num_entries
        for start in range(0, n, chunk):
            yield _read_file(file, detector, branches, series, layout, start, start + chunk)


@status(DONE)
def branches(path, *, detector: int, layout=None) -> dict:
    """The branch names of the first file of `path`: `{"events": [...], "det<N>": [...]}`, under the tree names of `layout`."""
    uproot = _uproot()
    layout = as_layout(layout)
    with uproot.open(_files(path)[0]) as f:
        event_tree, detector_tree = _trees(f, detector, layout)
        return {layout.event_tree: _branch_names(event_tree), layout.tree(detector): _branch_names(detector_tree)}


@status(DONE)
def missing(path, *, detector: int, branches, layout=None) -> list:
    """The requested `branches` (wildcards included) that the first file of `path` does not have, and that `read` fills with NaN."""
    uproot = _uproot()
    with uproot.open(_files(path)[0]) as f:
        event_tree, detector_tree = _trees(f, detector, as_layout(layout))
        return _wanted(branches, _branch_names(event_tree), _branch_names(detector_tree))[2]


# ---- writing: our quantities in the layout of the RQ files, under our own names

_BRANCH_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DUMP_LABEL = re.compile(r"^F(\d+)$")


def _series_number(series: str) -> float:
    digits = str(series).replace("_", "")
    if not digits.isdigit():
        raise ValueError(f"cannot make a series number of {series!r}: expected digits and underscores, like 24260424_145101")
    return float(int(digits))


def _dump_number(dump: str) -> float:
    m = _DUMP_LABEL.match(str(dump))
    if not m:
        raise ValueError(f"cannot make a dump number of {dump!r}: expected a label like F0001")
    return float(int(m.group(1)))


def _flat_quantities(quantities: ak.Array) -> dict:
    """`{branch name: float64 array}`: a record field `Side2pC: {adc_max}` becomes `Side2pC_adc_max`, a plain field keeps its name."""
    columns = {}
    for name in ak.fields(quantities):
        if name in KEY_COLUMNS:
            continue
        field = quantities[name]
        inner = ak.fields(field)
        for branch, values in ([(f"{name}_{k}", field[k]) for k in inner] if inner else [(name, field)]):
            if not _BRANCH_NAME.match(branch):
                raise ValueError(f"{branch!r} is not a usable branch name: letters, digits and underscores, not starting with a digit")
            values = np.asarray(ak.to_numpy(values))
            if values.dtype.kind in "USO":                       # text (trigger_type): a TTree branch is a number, so text is only in Parquet
                continue
            columns[branch] = values.astype(np.float64)
    return columns


@status(DONE)
def write(events: Events, path, *, detector: int, layout=None) -> list:
    """Write the quantities of `events` (their pulses are not written) as RQ-style ROOT files in the folder `path`; returns the
    files. One file per series and dump, `<series>_<dump>.root`, which `read` accepts (a folder of them is one dataset).

    Each file has the event tree (series, dump and event numbers, and `trigger_type` as a number if the events have it) and the tree of the detector (one branch
    `<channel>_<quantity>` for each quantity of each channel, our names), row-aligned, every branch a `double`. A
    `goldsluice` entry in `events.meta` (the provenance of a batch run) is stored as the string `infoDir/goldsluice`.
    `detector` is the number of the detector tree: it is never assumed. `layout`: the names to write (`Layout`, or a mapping). An existing file of the same name is replaced."""
    uproot = _uproot()
    layout = as_layout(layout)
    columns = _flat_quantities(events.quantities)
    if not columns:
        raise ValueError("the events have no quantities to write (only the keys)")
    series = np.array(events.quantities["series"].to_list(), dtype=object)
    dump = np.array(events.quantities["dump"].to_list(), dtype=object)
    event = np.asarray(ak.to_numpy(events.quantities["event"]), dtype=np.float64)
    trigger = None
    if TRIGGER_TYPE in ak.fields(events.quantities):
        labels = events.quantities[TRIGGER_TYPE].to_list()
        unknown = sorted({str(x) for x in labels} - set(TRIGGER_CODES))
        if unknown:
            raise ValueError(f"the trigger type {unknown} is not in rq_root.TRIGGER_CODES ({sorted(TRIGGER_CODES)}): add it there, "
                             f"with a number, before it can be written to a ROOT file")
        trigger = np.array([TRIGGER_CODES[str(x)] for x in labels], dtype=np.float64)
    folder = Path(path)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for pair in sorted({(a, b) for a, b in zip(series, dump)}):
        take = (series == pair[0]) & (dump == pair[1])
        n = int(take.sum())
        file = folder / f"{pair[0]}_{pair[1]}.root"
        with uproot.recreate(file) as f:
            tree = {layout.series: np.full(n, _series_number(pair[0])),
                    layout.dump: np.full(n, _dump_number(pair[1])),
                    layout.event: event[take]}
            if trigger is not None:
                tree[TRIGGER_TYPE] = trigger[take]
            f[f"{layout.directory}/{layout.event_tree}"] = tree
            f[f"{layout.directory}/{layout.tree(detector)}"] = {name: values[take] for name, values in columns.items()}
            if trigger is not None:
                f["infoDir/trigger_types"] = json.dumps(TRIGGER_CODES, sort_keys=True)
            if "goldsluice" in events.meta:
                f["infoDir/goldsluice"] = json.dumps(dict(events.meta["goldsluice"]), sort_keys=True, default=str)
        written.append(file)
    return written
