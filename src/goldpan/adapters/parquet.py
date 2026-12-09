"""The native format of goldpan and goldsluice: Parquet (specification, format version 1).

goldsluice writes it, goldpan reads it, and anything else can read it: the files use **plain Arrow types**, not extension
types, so Polars, DuckDB, pandas and pyarrow open them without goldpan. The design is in `GoldpanGoldsluice/2026-10-25`
and `2026-10-26` (log repository); this docstring is the specification.

**A dataset is a directory**::

    <dataset>/
        _goldpan.json                      the manifest
        <detector>/<series>_<dump>.parquet one file per series dump of a detector

The manifest is JSON: ``{"format": "goldpan-dataset", "format_version": 1, "streams": {<detector>: {"kind": "events",
"main_array": true, "detector": {...}, "files": [relative paths]}}}``. A stream is the table of one detector; only
streams of kind `events` exist so far (time series and ancillary streams are added later without changing this).
A single `.parquet` file is also a valid dataset for the reader.

**A file is the table of one detector's events**, one row per event, with these columns:

* `series` (string), `dump` (string), `event` (int64): the key that identifies an event (event numbers restart in every dump).
* `t_trigger` (float64, optional): the trigger time in seconds, on the clock named in the metadata key `clock`.
* `traces.<channel>.<segment>`: a fixed-size list column per channel and segment (the samples of one trace), any numeric
  dtype; `segment` is `main` for an ordinary trace. Channel and segment names contain no dot.
* every other column is a quantity (an RQ): a number, a string, a list of numbers (variable length is fine), or a struct of
  these (for example a struct per channel with `std` and `max`).

**Format 2** has one flat column per quantity (`CA_adc_max`). Format 1 nested the quantities of a channel in a struct column
(`CA: {adc_max}`); it is still read, as `CA_adc_max`.

**File metadata** (Parquet key-value, all strings): `goldpan.format_version` (an integer; a reader refuses a newer one),
`goldpan.detector` (JSON: `name`, `channels` with `name`, `role`, `unit`, `input`, and `segments` with `name`, `n_samples`,
`pretrigger_samples`, `glitch_samples`, `sample_period_s`, `start_s`) and `goldpan.meta` (JSON: provenance, units of the
quantities, the clock). Compression is `zstd`; row groups hold a few hundred events, so that a reader can skip groups and read
only some columns.

**Versioning.** An addition that old readers can ignore (a new quantity, a new metadata key) keeps the version; a change they
cannot read raises `goldpan.format_version`. The sample dataset in `python/tests/data/sample_dataset/` is read by the tests of
goldpan and is the file that goldsluice's tests read too.

**Where the files go is not decided here.** `write(events, path)` writes exactly where it is told and does not check that the folder is outside a Git repository: that guard, and the single output root (`GOLDSLUICE_OUTPUT`, see `goldpan.dataset`), belong to batch mode (`goldsluice run`, `goldsluice.batch.check_output_location`). Called by hand, keep the output outside the repository yourself.
"""
import fnmatch
import json
import re
import threading
from dataclasses import replace
from pathlib import Path
from typing import Iterator, Optional

import awkward as ak
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..config import PulseConfig
from ..data import KEY_COLUMNS, ChannelInfo, Detector, Events, RQData, Readout, Segment
from ..status import DONE, status

REVISION = 1
"""Raised by one when a change of this reader changes what it returns for the same file (a fix), so that `goldsluice run` redoes the outputs
made with the old one (`goldpan.adapters.revision`). Not for a change that leaves the results alone."""

FORMAT_VERSION = 2
MANIFEST = "_goldpan.json"
TRACE_PREFIX = "traces."
_SAFE = re.compile(r"^[A-Za-z0-9._-]+$")


# ---- the detector as JSON -------------------------------------------------------------------------------------------

def _detector_to_json(detector: Detector) -> dict:
    return {
        "name": detector.name,
        "channels": [{"name": c.name, "role": c.role, "unit": c.unit, "input": c.input} for c in detector.channels],
        "segments": [{"name": s.name, "n_samples": s.n_samples, "pretrigger_samples": s.config.pretrigger_samples,
                      "glitch_samples": s.config.glitch_samples, "sample_period_s": s.config.sample_period_s,
                      "start_s": s.start_s} for s in detector.readout.segments],
    }


def _detector_from_json(d: dict) -> Detector:
    segments = tuple(Segment(s["name"], s["n_samples"],
                             PulseConfig(s["pretrigger_samples"], s["glitch_samples"], s["sample_period_s"]), s["start_s"])
                     for s in d["segments"])
    return Detector(d["name"], tuple(ChannelInfo(c["name"], c["role"], c["unit"], c["input"]) for c in d["channels"]),
                    Readout(segments))


def _safe_name(kind: str, value: str) -> str:
    if not isinstance(value, str) or not _SAFE.match(value):
        raise ValueError(f"{kind} {value!r} cannot be used in a file name: use letters, digits, '.', '_' and '-' only")
    return value


def _check_names(events: Events) -> None:
    for c in events.detector.channels:
        if "." in c.name:
            raise ValueError(f"channel name {c.name!r} contains a dot; the format uses dots to separate channel and segment")
    for s in events.detector.readout.segments:
        if "." in s.name:
            raise ValueError(f"segment name {s.name!r} contains a dot")
    for f in events.quantities:
        if f.startswith(TRACE_PREFIX):
            raise ValueError(f"quantity {f!r} starts with 'traces.', which is reserved for trace columns")


# ---- writing ----------------------------------------------------------------------------------------------------

def _table(events: Events, meta_json: str) -> pa.Table:
    columns = dict(events.quantities)
    for (channel, segment), arr in events.traces.items():
        columns[f"{TRACE_PREFIX}{channel}.{segment}"] = arr
    table = ak.to_arrow_table(ak.Array(columns), extensionarray=False)
    return table.replace_schema_metadata({
        "goldpan.format_version": str(FORMAT_VERSION),
        "goldpan.detector": json.dumps(_detector_to_json(events.detector)),
        "goldpan.meta": meta_json,
    })


_MANIFEST_LOCK = threading.Lock()
"""Held while the manifest of a dataset is read and written, so that several threads of one process (`goldsluice run --workers N`) can
write different dumps into one dataset at the same time: the data files are written outside it."""


@status(DONE)
def stream_matches(path, detector: Detector) -> Optional[bool]:
    """Whether the stream of `detector.name` in the dataset at `path` was written with this detector (its channels and its readout).

    `None` when there is nothing to disagree with: the dataset does not exist yet, or has no stream of that name. `False` is the case in
    which `write` refuses to extend the stream (a different channel map, or a different readout such as another `pretrigger_samples`)."""
    manifest = Path(path) / MANIFEST
    if not manifest.exists():
        return None
    stream = json.loads(manifest.read_text(encoding="utf-8")).get("streams", {}).get(_safe_name("detector name", detector.name))
    if stream is None:
        return None
    return stream["detector"] == _detector_to_json(detector)


@status(DONE)
def write(events: Events, path, *, row_group_size: int = 256) -> None:
    """Write `events` into the dataset directory `path` (created if needed), one file per (series, dump).

    A file of the same series dump is replaced; the manifest gets the stream of this detector. Events added to an existing
    stream must have the same detector (channels and readout). `events.meta` must be JSON-serializable. Safe to call from several
    threads of one process for different dumps (the manifest is updated under a lock, the data files are written outside it); two
    processes writing into one dataset at the same time are not protected."""
    _check_names(events)
    try:
        meta_json = json.dumps(dict(events.meta))
    except TypeError as e:
        raise TypeError(f"events.meta must be JSON-serializable to be written: {e}") from None
    root = Path(path)
    name = _safe_name("detector name", events.detector.name)
    detector_json = _detector_to_json(events.detector)

    def load_manifest():
        manifest = {"format": "goldpan-dataset", "format_version": FORMAT_VERSION, "streams": {}}
        if (root / MANIFEST).exists():
            manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
            if manifest.get("format_version", 0) > FORMAT_VERSION:
                raise ValueError(f"{root} has format version {manifest['format_version']}, newer than this goldpan ({FORMAT_VERSION})")
            manifest["format_version"] = FORMAT_VERSION             # the files added are of the current format
        stream = manifest["streams"].setdefault(name, {"kind": "events", "main_array": True, "detector": detector_json, "files": []})
        if stream["detector"] != detector_json:
            raise ValueError(f"the stream {name!r} of {root} has a different detector (channels or readout); it cannot be extended")
        return manifest, stream

    with _MANIFEST_LOCK:
        load_manifest()                                       # refuse a different detector before anything is written

    (root / name).mkdir(parents=True, exist_ok=True)
    series, dump = events.quantities["series"].tolist(), events.quantities["dump"].tolist()
    written = []
    for s, d in sorted(set(zip(series, dump))):
        relative = f"{name}/{_safe_name('series', s)}_{_safe_name('dump', d)}.parquet"
        mask = np.array([a == s and b == d for a, b in zip(series, dump)])
        pq.write_table(_table(events.select(mask), meta_json), root / relative, compression="zstd", row_group_size=row_group_size)
        written.append(relative)

    with _MANIFEST_LOCK:                                       # read again: another thread may have added its files meanwhile
        manifest, stream = load_manifest()
        for relative in written:
            if relative not in stream["files"]:
                stream["files"].append(relative)
        stream["files"].sort()
        (root / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")


# ---- reading ----------------------------------------------------------------------------------------------------

def _files(path, detector: Optional[str]):
    """The files of the stream, and the root they are relative to."""
    p = Path(path)
    if p.is_file():
        return [p]
    if not (p / MANIFEST).exists():
        raise FileNotFoundError(f"{p} has no {MANIFEST}: it is not a goldpan dataset (a single .parquet file also works)")
    manifest = json.loads((p / MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("format_version", 0) > FORMAT_VERSION:
        raise ValueError(f"{p} has format version {manifest['format_version']}, newer than this goldpan ({FORMAT_VERSION})")
    streams = {k: v for k, v in manifest["streams"].items() if v.get("kind") == "events"}
    if detector is None:
        if len(streams) != 1:
            raise ValueError(f"{p} has several streams {sorted(streams)}: pass detector=<name>")
        detector = next(iter(streams))
    if detector not in streams:
        raise KeyError(f"{p} has no stream {detector!r}; it has {sorted(streams)}")
    return [p / f for f in streams[detector]["files"]]


def _open(file: Path):
    pf = pq.ParquetFile(file)
    md = pf.schema_arrow.metadata or {}
    version = int(md.get(b"goldpan.format_version", b"0"))
    if version < 1:
        raise ValueError(f"{file} is not a goldpan file (no goldpan.format_version)")
    if version > FORMAT_VERSION:
        raise ValueError(f"{file} has format version {version}, newer than this goldpan ({FORMAT_VERSION})")
    detector = _detector_from_json(json.loads(md[b"goldpan.detector"]))
    meta = json.loads(md.get(b"goldpan.meta", b"{}"))
    return pf, detector, meta


def _columns(pf, detector: Detector, channels) -> list:
    """The columns to read: every quantity column, and the trace columns of the channels asked for (all if None)."""
    if channels is not None:
        for c in channels:
            detector.channel(c)                                           # KeyError for an unknown channel
    wanted = None if channels is None else set(channels)
    out = []
    for name in pf.schema_arrow.names:
        if name.startswith(TRACE_PREFIX):
            if wanted is None or name.split(".", 2)[1] in wanted:
                out.append(name)
        else:
            out.append(name)
    return out


def _to_events(table: pa.Table, detector: Detector, meta: dict) -> Events:
    arr = ak.from_arrow(table)
    traces, quantities = {}, {}
    for name in ak.fields(arr):
        if name.startswith(TRACE_PREFIX):
            _, channel, segment = name.split(".", 2)
            traces[(channel, segment)] = ak.to_numpy(arr[name])
        else:
            quantities[name] = arr[name]
    return Events(detector, traces, ak.Array(quantities), meta)


@status(DONE)
def _same_columns(parts: list) -> list:
    """The `Events` of several files with the same quantity columns: one that a file has not (a step that runs on some sources only) is
    NaN for its events."""
    names = list(dict.fromkeys(name for part in parts for name in part.quantities))
    return [part if len(part.quantities) == len(names) else
            Events(part.detector, dict(part.traces),
                   {k: part.quantities[k] if k in part.quantities else np.full(part.n_events, np.nan) for k in names}, dict(part.meta))
            for part in parts]


def read(path, *, detector: Optional[str] = None, channels=None, events=None) -> Events:
    """Read the stream of one detector of a dataset (or a single file) into one `Events`.

    `detector` names the stream when the dataset has several; `channels` limits the trace columns that are read; `events` is a
    slice or a list of positions to keep (applied after reading: for a dataset larger than memory use `iter_chunks`)."""
    parts = []
    files = _files(path, detector)
    for file in files:
        pf, det, meta = _open(file)
        try:
            parts.append(_to_events(pf.read(columns=_columns(pf, det, channels)), det, meta))
        finally:
            pf.close()
    result = Events.concatenate(*_same_columns(parts))
    result = Events(result.detector, dict(result.traces), result.quantities,
                    {**dict(parts[0].meta), "source_files": [str(f) for f in files]})
    if events is not None:
        n = result.n_events
        result = result.select(np.arange(n)[events] if isinstance(events, slice) else np.asarray(events))
    return result


def _leaves(pf) -> dict:
    """`{flat name: (column, field or None)}` for every quantity column of a file: a nested record `CA: {adc_max}` (format 1) is
    `CA_adc_max`; a flat column keeps its name. The trace columns are not listed."""
    out = {}
    for field in pf.schema_arrow:
        if field.name.startswith(TRACE_PREFIX):
            continue
        if pa.types.is_struct(field.type):
            for i in range(field.type.num_fields):
                out[f"{field.name}_{field.type.field(i).name}"] = (field.name, field.type.field(i).name)
        else:
            out[field.name] = (field.name, None)
    return out


def _as_numpy(array):
    if isinstance(array, pa.ChunkedArray):
        array = array.combine_chunks() if array.num_chunks != 1 else array.chunk(0)
    if pa.types.is_list(array.type) or pa.types.is_large_list(array.type) or pa.types.is_fixed_size_list(array.type):
        return ak.from_arrow(array)                                   # ragged: stays awkward
    if pa.types.is_string(array.type) or pa.types.is_large_string(array.type):
        return np.array(array.to_pylist(), dtype=str)
    return array.to_numpy(zero_copy_only=False)


@status(DONE)
def read_rq(path, rqs=None, *, detector: Optional[str] = None) -> RQData:
    """The quantities of the stream of one detector (or a single file) as an `RQData`: no traces are read. `rqs`: the names to read
    (`*` and `?` allowed), `None` for all; a plain name that is not there is NaN. Only the columns asked for are read. Names:
    the column's own name, and `<channel>_<quantity>` for a record column of a format 1 file.

    The tables of the files are joined as Arrow tables and each column is made a numpy array once, which keeps the peak memory near
    the size of the result (a dataset of thousands of files and millions of events)."""
    tables, seen = [], []
    for file in _files(path, detector):
        pf, _, _ = _open(file)
        leaves = _leaves(pf)
        wanted = [k for k in KEY_COLUMNS if k in leaves]
        for name in (list(leaves) if rqs is None else rqs):
            if any(c in name for c in "*?["):
                hits = [k for k in leaves if fnmatch.fnmatchcase(k, name)]
            else:
                hits = [name] if name in leaves else []
            wanted += [h for h in hits if h not in wanted]
        sources = [leaves[k][0] if leaves[k][1] is None else f"{leaves[k][0]}.{leaves[k][1]}" for k in wanted]
        try:
            table = pf.read(columns=list(dict.fromkeys(sources))).flatten().select(sources).rename_columns(wanted)
        finally:
            pf.close()
        tables.append(table)
        seen += [k for k in wanted if k not in seen]
    joined = pa.concat_tables(tables, promote_options="permissive")          # a column a file lacks is null, so NaN below
    out = RQData()
    for k in seen:
        column = joined.column(k)
        out[k] = _as_numpy(column)
    n = joined.num_rows
    for name in (rqs or []):
        if not any(c in name for c in "*?[") and name not in out:
            out[name] = np.full(n, np.nan)
    return out


@status(DONE)
def iter_chunks(path, *, chunk: int = 256, detector: Optional[str] = None, channels=None) -> Iterator[Events]:
    """Yield the events of the stream as `Events` of at most `chunk` events, file by file, without reading a file at once.

    This is how a dataset larger than memory is processed; the functions of goldpan work on any chunk."""
    for file in _files(path, detector):
        pf, det, meta = _open(file)
        meta = {**meta, "source_file": str(file)}
        try:
            for batch in pf.iter_batches(batch_size=chunk, columns=_columns(pf, det, channels)):
                yield _to_events(pa.Table.from_batches([batch]), det, meta)
        finally:
            pf.close()
