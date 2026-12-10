"""The complete example adapter of the guide "Writing an adapter" (docs/guides/writing-an-adapter.md).

The format is invented and as small as can be: a NumPy `.npz` file with one array `(n_events, n_samples)` per channel, an optional
`event` array and an optional `period_s` (seconds per sample). Everything an adapter has to do is here, in one page:

* the user names the detector and the readout (`config`); the adapter never assumes them;
* the one thing the file knows (its sample period) is checked against the readout the user named;
* the traces become an `Events`, whose constructor checks the shapes and the key fields and makes the traces read-only;
* `iter_chunks` gives the same events in pieces, reading the file as it goes; `write` makes a file that `read` reads back.
"""
import zipfile
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
from numpy.lib import format as npy

from goldpan.config import PulseConfig
from goldpan.data import ChannelInfo, Detector, Events, Readout

NOT_CHANNELS = ("event", "period_s")


def read(path, *, detector_name: str, config: PulseConfig, channels: Optional[list] = None, series: str = "",
         dump: str = "F0000") -> Events:
    """The events of an `.npz` file; `channels` names the arrays to read (default: all that are not `event` or `period_s`)."""
    with np.load(path) as f:
        names = list(channels) if channels else [k for k in f.files if k not in NOT_CHANNELS]
        missing = [n for n in names if n not in f.files]
        if missing:
            raise KeyError(f"{path} has no arrays {missing}; it has {f.files}")
        if "period_s" in f.files and config.sample_period_s is not None:
            in_file = float(f["period_s"])
            if abs(in_file - config.sample_period_s) > 0.01 * config.sample_period_s:
                raise ValueError(f"the file samples every {in_file * 1e6:g} us but the readout you gave says "
                                 f"{config.sample_period_s * 1e6:g} us")
        traces = {n: f[n] for n in names}
        event = f["event"] if "event" in f.files else None
    n_samples = next(iter(traces.values())).shape[1]
    detector = Detector(detector_name, tuple(ChannelInfo(n, role="phonon") for n in names), Readout.single(n_samples, config))
    return Events.from_arrays(detector, traces, series=series, dump=dump, event=event,
                              meta={"adapter": "npz", "source": str(Path(path))})


def _blocks(archive: zipfile.ZipFile, name: str, chunk: int) -> Iterator[np.ndarray]:
    """The array `name` of an open `.npz`, `chunk` events at a time, without reading the rest of it."""
    with archive.open(name + ".npy") as f:
        version = npy.read_magic(f)                     # each member is a .npy file: a header, then the numbers
        read_header = npy.read_array_header_1_0 if version == (1, 0) else npy.read_array_header_2_0
        shape, fortran_order, dtype = read_header(f)
        if fortran_order and len(shape) > 1:
            raise NotImplementedError(f"the array {name} is stored in Fortran order, which this adapter does not read in pieces")
        row = shape[1:]
        row_bytes = dtype.itemsize * int(np.prod(row))
        for start in range(0, shape[0], chunk):
            n = min(chunk, shape[0] - start)
            yield np.frombuffer(f.read(n * row_bytes), dtype=dtype).reshape((n, *row))


def iter_chunks(path, *, detector_name: str, config: PulseConfig, chunk: int = 256, channels: Optional[list] = None,
                series: str = "", dump: str = "F0000") -> Iterator[Events]:
    """The events of `read`, at most `chunk` at a time, reading the file once from the start."""
    with np.load(path) as f:                            # opening reads the list of names, not the arrays
        names = list(channels) if channels else [k for k in f.files if k not in NOT_CHANNELS]
        missing = [n for n in names if n not in f.files]
        if missing:
            raise KeyError(f"{path} has no arrays {missing}; it has {f.files}")
        if "period_s" in f.files and config.sample_period_s is not None:
            in_file = float(f["period_s"])
            if abs(in_file - config.sample_period_s) > 0.01 * config.sample_period_s:
                raise ValueError(f"the file samples every {in_file * 1e6:g} us but the readout you gave says "
                                 f"{config.sample_period_s * 1e6:g} us")
        has_event = "event" in f.files
    with zipfile.ZipFile(path) as archive:              # an .npz is a zip file: read its members a piece at a time
        columns = [_blocks(archive, n, chunk) for n in names]
        events = _blocks(archive, "event", chunk) if has_event else None
        start = 0
        for blocks in zip(*columns):
            n = len(blocks[0])
            event = next(events) if has_event else np.arange(start, start + n)      # numbered through the file, not per chunk
            detector = Detector(detector_name, tuple(ChannelInfo(c, role="phonon") for c in names),
                                Readout.single(blocks[0].shape[1], config))
            yield Events.from_arrays(detector, dict(zip(names, blocks)), series=series, dump=dump, event=event,
                                     meta={"adapter": "npz", "source": str(Path(path))})
            start += n


def write(events: Events, path) -> None:
    """A file that `read` reads back: one array per channel, the event numbers and the sample period."""
    config = events.detector.readout.config()
    arrays = {n: events.trace(n) for n in events.detector.channel_names()}
    with open(path, "wb") as f:                      # a file object: np.savez would add ".npz" to a path
        np.savez(f, event=np.asarray(events.quantities["event"]), period_s=config.sample_period_s, **arrays)
