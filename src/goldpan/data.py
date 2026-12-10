"""The in-memory container of one detector's events: traces, quantities, readout, provenance.

This is the middle of the design in `GoldpanGoldsluice/2026-10-25` (log repository): file formats live in adapters, the
functions of goldpan are pure, and what passes between them is an `Events`, **immutable**. The simplest version is
built first: one detector, and the traces of a channel are held in named *segments* (here only the default,
`"main"`), so that hybrid sampling later (a coarse and a fine segment) changes no signature and no file.

An `Events` has

* a `Detector`: its name, its channels (name, role, the readout unit and input they come through) and its `Readout`
  (the segments of a trace, each with a `PulseConfig`);
* `traces`: `{(channel, segment): array of shape (n_events, n_samples_of_the_segment)}`, read-only (use `ev.trace(channel)`);
* `quantities`: an `RQData` (flat columns, one entry per event, read-only). The first identify the event, `series`, `dump` and
  `event` (event numbers restart in every dump), and `t_trigger` (seconds on the clock named in `meta["clock"]`) may follow; the
  rest are the quantities (RQs), one column each (`A_max`; a variable-length list is an awkward column).
* `meta`: provenance (source files, program versions, units of the quantities, the clock).

Nothing here opens a file. Build one by hand with `Events.from_arrays` (for a notebook or a test) or get one from an
adapter.
"""
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Optional

import awkward as ak
import numpy as np

from .config import PulseConfig

MAIN = "main"
"""The name of the default segment of a trace."""

KEY_COLUMNS = ("series", "dump", "event")
"""The fields that identify an event in `Events.quantities`; they cannot be replaced by `with_quantities`."""

TIME_COLUMN = "t_trigger"
"""The optional field with the trigger time in seconds, on the clock named in `Events.meta["clock"]`."""


class RQData(dict):
    """The one structure for RQs (processed quantities), whatever file they came from: a `dict` of column name -> numpy array, one
    row per event, with the key columns `series`, `dump` and `event` first and then one column per quantity under a flat name
    (`CAmax`, `CA_adc_max`). A column is a numpy array (an awkward array where a quantity is ragged; text is an array of strings).
    Every reader returns it (`goldpan.rqdata.load`, `adapters.rq_root.read`, `adapters.parquet.read_rq`) and the cuts take it.

    `.skipped`, `.files` and `.dataset` are what `rqdata.load` records (series with no file, the files read, what was asked for).
    The link to pulses is by key: `goldpan.adapters.rq.attach(events, rq)`, and `rows_of`/`select` below."""
    skipped: tuple = ()
    files: dict = {}
    dataset = None

    def __init__(self, *args, **columns):
        super().__init__()
        for name, values in dict(*args, **columns).items():
            dict.__setitem__(self, name, _from_list(values))

    def __setitem__(self, name, values):
        dict.__setitem__(self, name, _from_list(values))

    def setdefault(self, name, default=None):
        if name not in self:
            self[name] = default
        return self[name]

    def update(self, *args, **columns):
        for name, values in dict(*args, **columns).items():
            self[name] = values

    def __ior__(self, other):
        self.update(other)
        return self

    @property
    def n_events(self) -> int:
        """The number of rows (events)."""
        for v in self.values():
            return len(v)
        return 0

    @property
    def fields(self) -> list:
        """The column names, key columns first."""
        return list(self)

    def equals(self, other) -> bool:
        """Same column names in the same order and the same values (NaN equals NaN)."""
        if list(self) != list(other):
            return False
        for name in self:
            a, b = self[name], other[name]
            if isinstance(a, ak.Array) or isinstance(b, ak.Array):
                if ak.to_list(a) != ak.to_list(b):
                    return False
                continue
            a, b = np.asarray(a), np.asarray(b)
            if a.shape != b.shape or not (np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f" else np.array_equal(a, b)):
                return False
        return True

    def take(self, index) -> "RQData":
        """The rows at `index` (positions, a boolean mask or a slice) as a new `RQData` (the file bookkeeping is kept)."""
        out = RQData({k: v[index] for k, v in self.items()})
        out.skipped, out.files, out.dataset = self.skipped, self.files, self.dataset
        return out

    def rows_of(self, events, on=KEY_COLUMNS) -> np.ndarray:
        """For each event of `events` (an `Events`, or any table with the key fields) the position of its row here, matched on `on`.
        `ValueError` if a row key occurs twice, or an event has no row (the message names the first)."""
        on = tuple(on)
        for k in on:
            if k not in self:
                raise ValueError(f"the table has no field {k!r} to match on; they have {self.fields[:6]}...")
        own = _key_codes([self[k] for k in on], [_key_column(events, k) for k in on])
        mine, theirs = own
        order = np.argsort(mine, kind="stable")
        sorted_keys = mine[order]
        if len(sorted_keys) > 1 and (sorted_keys[1:] == sorted_keys[:-1]).any():
            dup = order[1:][sorted_keys[1:] == sorted_keys[:-1]][0]
            raise ValueError(f"the table has two rows with {dict(zip(on, (self[k][dup].item() for k in on)))}: cannot match on {list(on)}")
        at = np.searchsorted(sorted_keys, theirs)
        at = np.minimum(at, max(len(sorted_keys) - 1, 0))
        found = (sorted_keys[at] == theirs) if len(sorted_keys) else np.zeros(len(theirs), dtype=bool)
        if not found.all():
            first = int(np.flatnonzero(~found)[0])
            first_key = {k: _key_column(events, k)[first].item() for k in on}
            raise ValueError(f"{int((~found).sum())} of {len(theirs)} events have no row in the table on {list(on)}; first: {first_key}")
        return order[at]

    def select(self, events, on=KEY_COLUMNS) -> "RQData":
        """The rows that belong to `events`, in the order of `events` (`take(rows_of(events))`)."""
        return self.take(self.rows_of(events, on))

    def with_metadata(self, table) -> "RQData":
        """A copy with the run metadata (high voltage, trigger setting, ...) added as columns, by series. `table`: the path of a CSV
        (`goldpan.runmeta.read_table`) or that table. A column with the name of an existing one is refused."""
        from . import runmeta
        columns = runmeta.per_event(np.asarray(self["series"]).tolist(), runmeta.read_table(table) if isinstance(table, (str, bytes)) or hasattr(table, "__fspath__") else table)
        clash = sorted(set(columns) & set(self))
        if clash:
            raise ValueError(f"the run metadata column(s) {clash} have the name of an RQ column; rename them in the table")
        out = RQData({**self, **{k: np.asarray(v) for k, v in columns.items()}})
        out.skipped, out.files, out.dataset = self.skipped, self.files, self.dataset
        return out

    @classmethod
    def concatenate(cls, *parts: "RQData") -> "RQData":
        """The rows of `parts` one after the other; a column that a part lacks is NaN for its rows."""
        names = []
        for part in parts:
            names += [k for k in part if k not in names]
        out = cls()
        for k in names:
            pieces = [part[k] if k in part else np.full(part.n_events, np.nan) for part in parts]
            out[k] = (ak.concatenate(pieces) if any(isinstance(x, ak.Array) for x in pieces) else np.concatenate(pieces))
        return out

    @classmethod
    def from_awkward(cls, table) -> "RQData":
        """An `RQData` from an awkward table with one record per event (the key fields first; a nested record `CA: {max}` becomes `CA_max`)."""
        out = cls()
        for name in ak.fields(table):
            inner = ak.fields(table[name])
            for key, column in ([(f"{name}_{i}", table[name][i]) for i in inner] if inner else [(name, table[name])]):
                out[key] = _column(column, str_ok=True)
        return out

    def to_awkward(self) -> ak.Array:
        """The same rows as an awkward table of flat fields."""
        return ak.Array({k: v for k, v in self.items()})


class _ReadOnly(RQData):
    """The `RQData` of an `Events`: columns cannot be added, replaced or removed (use `Events.with_quantities`)."""

    def _refuse(self, *args, **kwargs):
        raise TypeError("the quantities of an Events are read-only; use Events.with_quantities")

    __setitem__ = __delitem__ = __ior__ = pop = popitem = update = setdefault = clear = _refuse

    def take(self, index) -> RQData:
        return RQData(self).take(index)


def _freeze(columns: dict) -> "_ReadOnly":
    """A read-only `RQData` of `columns` (numpy arrays made non-writeable views)."""
    out = _ReadOnly.__new__(_ReadOnly)
    for k, v in columns.items():
        if isinstance(v, np.ndarray):
            v = v.view()
            v.flags.writeable = False
        dict.__setitem__(out, k, v)
    return out


def _from_list(values):
    """A column given as a list or tuple as the array it stands for (awkward if its entries differ in length); anything else as it is."""
    if not isinstance(values, (list, tuple)):
        return values
    try:
        array = np.asarray(values)
    except ValueError:
        return ak.Array(values)
    return ak.Array(values) if array.dtype.kind == "O" else array


def _flat(name, values):
    """`[(column name, values)]`: a record (a dict, or an awkward array of records) `A: {max}` becomes `A_max`; anything else keeps its name."""
    if isinstance(values, Mapping):
        return [pair for k, v in values.items() for pair in _flat(f"{name}_{k}", v)]
    if isinstance(values, ak.Array) and ak.fields(values):
        return [pair for k in ak.fields(values) for pair in _flat(f"{name}_{k}", values[k])]
    if isinstance(values, ak.Array):
        return [(name, _column(values))]
    try:
        array = np.asarray(values)
    except ValueError:                                    # lists of different lengths: a ragged column
        return [(name, ak.Array(values))]
    return [(name, ak.Array(values) if array.dtype.kind == "O" else array)]


def _as_quantities(source) -> dict:
    """Flat columns from an `RQData`, a mapping of columns (records allowed) or an awkward table of records."""
    if isinstance(source, ak.Array):
        source = {f: source[f] for f in ak.fields(source)}
    return dict(pair for name, values in source.items() for pair in _flat(name, values))


def _column(values, str_ok=False):
    try:
        arr = ak.to_numpy(values)
    except Exception:
        return values                                     # ragged: stays awkward
    if arr.dtype.kind == "O":
        return np.array(ak.to_list(values), dtype=str)
    return arr


def _key_column(table, name) -> np.ndarray:
    """The column `name` of an `Events` (its quantities), an `RQData` or an awkward table, as a numpy array."""
    source = table.quantities if hasattr(table, "quantities") else table
    column = source[name]
    arr = column if isinstance(column, np.ndarray) else _column(column, str_ok=True)
    return np.asarray(arr)


def _key_codes(mine: list, theirs: list):
    """One integer per row of each side so that equal keys have equal codes (numpy only, no Python loop over events)."""
    codes_mine = np.zeros(len(mine[0]), dtype=np.int64)
    codes_theirs = np.zeros(len(theirs[0]), dtype=np.int64)
    for a, b in zip(mine, theirs):
        both = np.concatenate([np.asarray(a).astype(str) if np.asarray(a).dtype.kind in "USO" else np.asarray(a),
                               np.asarray(b).astype(str) if np.asarray(b).dtype.kind in "USO" else np.asarray(b)])
        _, inverse = np.unique(both, return_inverse=True)
        radix = int(inverse.max()) + 1 if len(inverse) else 1
        codes_mine = codes_mine * radix + inverse[:len(a)]
        codes_theirs = codes_theirs * radix + inverse[len(a):]
        _, inverse = np.unique(np.concatenate([codes_mine, codes_theirs]), return_inverse=True)       # small codes again: no overflow
        codes_mine, codes_theirs = inverse[:len(codes_mine)].astype(np.int64), inverse[len(codes_mine):].astype(np.int64)
    return codes_mine, codes_theirs


@dataclass(frozen=True)
class ChannelInfo:
    name: str
    """The channel's name, unique inside its detector (for example `Side2pC`)."""

    role: Optional[str] = None
    """What the channel measures (`phonon`, `charge`, ...), so that a cut can be applied to every channel of a role."""

    unit: Optional[str] = None
    """The readout unit (a board) the channel comes through, if that matters."""

    input: Optional[str] = None
    """The input on that unit."""


@dataclass(frozen=True)
class Segment:
    name: str
    """The segment's name: `main` for an ordinary trace, `coarse` and `fine` for hybrid sampling."""

    n_samples: int
    """Samples per trace in this segment."""

    config: PulseConfig
    """The readout of this segment: its pretrigger window, glitch samples and sample period."""

    start_s: Optional[float]
    """Time of the first sample relative to the trigger, in seconds (negative before it); `None` if unknown."""

    @classmethod
    def main(cls, n_samples: int, config: PulseConfig) -> "Segment":
        """The ordinary single segment: the trigger is sample `config.pretrigger_samples`."""
        start = None if config.sample_period_s is None else -config.pretrigger_samples * config.sample_period_s
        return cls(MAIN, n_samples, config, start)


@dataclass(frozen=True)
class Readout:
    segments: tuple
    """The `Segment` objects of a trace, with unique names."""

    def __post_init__(self):
        object.__setattr__(self, "segments", tuple(self.segments))
        names = [s.name for s in self.segments]
        if not names:
            raise ValueError("a Readout needs at least one segment")
        if len(set(names)) != len(names):
            raise ValueError(f"segment names must be unique, got {names}")

    @classmethod
    def single(cls, n_samples: int, config: PulseConfig) -> "Readout":
        """A readout with the one segment `main`."""
        return cls((Segment.main(n_samples, config),))

    def segment(self, name: str = MAIN) -> Segment:
        for s in self.segments:
            if s.name == name:
                return s
        raise KeyError(f"no segment {name!r}; this readout has {[s.name for s in self.segments]}")

    def config(self, name: str = MAIN) -> PulseConfig:
        """The `PulseConfig` to pass to the functions of goldpan for this segment."""
        return self.segment(name).config

    def time_axis(self, name: str = MAIN) -> np.ndarray:
        """Time of each sample of the segment in seconds relative to the trigger (needs the sample period and start)."""
        seg = self.segment(name)
        if seg.config.sample_period_s is None or seg.start_s is None:
            raise ValueError(f"segment {name!r} has no sample period or start time, so it has no time axis")
        return seg.start_s + np.arange(seg.n_samples) * seg.config.sample_period_s


@dataclass(frozen=True)
class Detector:
    name: str
    """The detector's name, unique inside a dataset."""

    channels: tuple
    """The `ChannelInfo` objects of the detector, with unique names."""

    readout: Readout
    """How its traces are sampled."""

    def __post_init__(self):
        object.__setattr__(self, "channels", tuple(self.channels))
        names = [c.name for c in self.channels]
        if len(set(names)) != len(names):
            raise ValueError(f"channel names must be unique inside detector {self.name!r}, got {names}")

    def channel_names(self) -> list:
        """The names of the channels, in order."""
        return [c.name for c in self.channels]

    def channel(self, name: str) -> ChannelInfo:
        """The `ChannelInfo` called `name`."""
        for c in self.channels:
            if c.name == name:
                return c
        raise KeyError(f"detector {self.name!r} has no channel {name!r}; it has {self.channel_names()}")

    def channels_with_role(self, role: str) -> list:
        """The names of the channels whose role is `role`, in order."""
        return [c.name for c in self.channels if c.role == role]


@dataclass(frozen=True, eq=False)
class Events:
    detector: Detector
    """The detector these events were recorded by."""

    traces: Mapping[tuple, np.ndarray]
    """``{(channel, segment): (n_events, n_samples)}``, read-only views."""

    quantities: RQData
    """The key columns, the optional `t_trigger`, then one flat column per quantity (`A_max`); read-only (`with_quantities` adds columns)."""

    meta: Mapping[str, Any] = field(default_factory=dict)
    """Provenance and units; a read-only copy."""

    def __post_init__(self):
        q = _freeze(_as_quantities(self.quantities))
        missing = [k for k in KEY_COLUMNS if k not in q]
        if missing:
            raise ValueError(f"quantities must have the key fields {list(KEY_COLUMNS)}; missing {missing}")
        n = q.n_events
        wrong = {k: len(v) for k, v in q.items() if len(v) != n}
        if wrong:
            raise ValueError(f"quantities must have one entry per event ({n}); got {wrong}")
        views = {}
        for key, arr in dict(self.traces).items():
            if not (isinstance(key, tuple) and len(key) == 2):
                raise ValueError(f"traces are keyed by (channel, segment), got {key!r}")
            channel, segment = key
            self.detector.channel(channel)                       # raises KeyError for an unknown channel
            seg = self.detector.readout.segment(segment)         # and for an unknown segment
            arr = np.asarray(arr)
            if arr.ndim != 2 or arr.shape != (n, seg.n_samples):
                raise ValueError(f"traces[{key}] has shape {arr.shape}, expected ({n}, {seg.n_samples})")
            view = arr.view()
            view.flags.writeable = False
            views[key] = view
        object.__setattr__(self, "quantities", q)
        object.__setattr__(self, "traces", MappingProxyType(views))
        object.__setattr__(self, "meta", MappingProxyType(dict(self.meta)))

    @classmethod
    def from_arrays(cls, detector: Detector, traces: Mapping[str, Any], *, series="", dump="", event=None,
                    quantities: Optional[Mapping[str, Any]] = None, meta: Optional[Mapping[str, Any]] = None) -> "Events":
        """Build `Events` by hand: `traces` is `{channel: (n_events, n_samples)}` (segment `main`).

        `series` and `dump` are one value for every event or one per event; `event` defaults to 0, 1, 2, ...
        `quantities` adds more columns."""
        arrays = {c: np.asarray(a) for c, a in traces.items()}
        if not arrays:
            raise ValueError("traces is empty")
        n = len(next(iter(arrays.values())))
        event = np.arange(n) if event is None else np.asarray(event)
        columns = {
            "series": np.broadcast_to(np.asarray(series), (n,)),
            "dump": np.broadcast_to(np.asarray(dump), (n,)),
            "event": event,
        }
        for name, values in (quantities or {}).items():
            if name in KEY_COLUMNS:
                raise ValueError(f"{name!r} is a key field and is given by its own argument")
            columns[name] = values
        return cls(detector, {(c, MAIN): a for c, a in arrays.items()}, columns, dict(meta or {}))

    @property
    def n_events(self) -> int:
        return self.quantities.n_events

    def __len__(self) -> int:
        return self.n_events

    def __repr__(self) -> str:
        return (f"Events(detector={self.detector.name!r}, n_events={self.n_events}, "
                f"traces={sorted(self.traces)}, quantities={list(self.quantities)})")

    def trace(self, channel: str, segment: str = MAIN) -> np.ndarray:
        """The read-only array `(n_events, n_samples)` of a channel's segment."""
        try:
            return self.traces[(channel, segment)]
        except KeyError:
            raise KeyError(f"no traces for channel {channel!r}, segment {segment!r}; have {sorted(self.traces)}") from None

    def time_axis(self, segment: str = MAIN) -> np.ndarray:
        """Time of each sample of `segment`, seconds relative to the trigger, from this detector's own readout."""
        return self.detector.readout.time_axis(segment)

    def select(self, where) -> "Events":
        """The events where `where` is True (a boolean array of length `n_events`) or at the given integer positions."""
        where = np.asarray(where)
        if where.dtype == bool and where.shape != (self.n_events,):
            raise ValueError(f"a mask must have shape ({self.n_events},), got {where.shape}")
        idx = np.flatnonzero(where) if where.dtype == bool else where
        return Events(self.detector, {k: a[idx] for k, a in self.traces.items()}, self.quantities.take(idx), dict(self.meta))

    def with_quantities(self, **columns) -> "Events":
        """A new `Events` with columns added or replaced; each value has one entry per event. A record (a dict or an awkward record
        array) `A: {max}` is added as the column `A_max`. Key columns cannot be replaced."""
        q = dict(self.quantities)
        for name, values in columns.items():
            if name in KEY_COLUMNS:
                raise ValueError(f"{name!r} identifies the events and cannot be replaced")
            for key, column in _flat(name, values):
                if len(column) != self.n_events:
                    raise ValueError(f"column {key!r} has {len(column)} entries for {self.n_events} events")
                q[key] = column
        return Events(self.detector, dict(self.traces), q, dict(self.meta))

    @staticmethod
    def concatenate(*events: "Events") -> "Events":
        """The events of several `Events` of the same detector, one after another (meta of the first is kept)."""
        if not events:
            raise ValueError("nothing to concatenate")
        first = events[0]
        for other in events[1:]:
            if other.detector != first.detector:
                raise ValueError("cannot concatenate events of different detectors or readouts")
            if sorted(other.traces) != sorted(first.traces):
                raise ValueError("cannot concatenate events with different traces")
            if sorted(other.quantities) != sorted(first.quantities):
                raise ValueError("cannot concatenate events with different quantities")
        traces = {k: np.concatenate([e.traces[k] for e in events], axis=0) for k in first.traces}
        return Events(first.detector, traces, RQData.concatenate(*[e.quantities for e in events]), dict(first.meta))
