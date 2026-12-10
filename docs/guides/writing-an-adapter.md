# Writing an adapter

An **adapter** is the only code that knows a file format. It turns one storage (a ROOT file, a folder of binary dumps, your lab's own format) into the objects the rest of `goldpan` works on; everything else in the library sees arrays and never a file.

Four exist:

- `idx` reads the idx dumps of the NSDF archive, and `midas_scdms` reads **SuperCDMS** MIDAS files (not any MIDAS file: MIDAS leaves what is inside an event to each experiment; `midas` is the older name of this adapter and still works). Both give an `Events`: the traces, with their quantities (an `RQData`) beside them.
- `parquet` reads goldpan's own format: `read` for traces (an `Events`), `read_rq` for quantities (an `RQData`).
- `rq_root` reads processed quantities (RQs) from ROOT files into an `RQData`.

A new one is a small Python module. Start from the complete example in [`tests/example_adapter.py`](https://github.com/villano-lab/goldpan/blob/develop/tests/example_adapter.py) (about 50 lines, tested), then follow this page.

Events are identified by three **key** values, which every adapter must provide:

- **series:** the name of one stretch of data taking (SuperCDMS names it by the date and time it started);
- **dump:** one file of a series, labelled `F0001`, `F0002`, ...;
- **event:** the number of the event. It starts again in every dump, so it takes all three to name one event.

## 1. Which shape

- **Events adapter:** file to `goldpan.data.Events`: the traces of one detector (read-only arrays, one per channel) and the quantities in an `RQData` (flat columns, such as `A_max`). Use it for anything with waveforms. Examples: `idx`, `parquet` and `midas_scdms`.
- **Table adapter:** file to an `RQData`, for processed values without traces. `goldpan.data.RQData` is the one structure for RQs. It is a table with one row per event and one column (a NumPy array) per quantity, after the key columns `series`, `dump` and `event`. `rqdata.load` reads these tables with a cache. Example: `rq_root`.

Copy `rq_root` when writing a new table adapter. Yours should likewise:

- have the caller of `read` name the detector, rather than assuming one;
- fill a missing branch (column) with NaN instead of failing.

To test that your key columns are right, make a small `Events` with the same `series`, `dump` and `event` numbers, and join your table to it:

```python
from goldpan.adapters import rq
from goldpan.testing import make_events

table = my_module.read("sample.file")
events = make_events(series="24260424_145101", dump="F0001", event=[1, 2, 3])
joined = rq.attach(events, table)
```

`attach` matches rows on `series`, `dump` and `event`, and raises an error for an event that the table does not have. With real data, the `Events` comes from reading the traces of the same events.

## 2. The rules every adapter follows

| Rule | Why |
|---|---|
| **The caller names the detector, the channels and the readout.** `read(path, *, detector_name, config, ...)`, plus a channel map such as `{"A": 0}` when the file numbers its channels. Never a default. | A wrong default sample period would change every time and energy without any error. |
| **Check your arguments against the file.** Where the file records something that was also passed to `read`, such as the sample period in `config`, compare them and raise a `ValueError` that gives both values. Raise an error too if a requested channel is not in the file. | For example, `midas_scdms` raises an error if you say the samples are 0.8 us apart and the file says they are 1.6 us. |
| **The key is `series`, `dump`, `event`.** Event numbers restart in every dump. Take series and dump from the file name unless the caller gives them. | Without the dump, two events share a number. |
| **Build with `Events.from_arrays(...)`** (or `Events(...)`). The constructor checks the shapes and the key, and makes the traces read-only. | You cannot return a malformed `Events`. |
| **Keep the file's dtype** (`uint16` stays `uint16`); times in seconds; `meta` holds provenance (`adapter`, `source`, run information) and only JSON-friendly values. | Parquet stores `meta` as JSON; no hidden conversions. |
| **Skip and count, never invent.** Events without the channels asked for are skipped and counted in `meta`. | A silent wrong join corrupts a result. |
| **If the file is cut off partway,** return the events you could read and set `meta["complete"] = False`, without raising an error. | A run that was interrupted still has good events. |
| **If the file uses a feature your adapter cannot read yet,** raise `NotImplementedError` and name the feature. | For example, `midas_scdms` does this for hybrid sampling, where parts of one trace are sampled at different rates. |
| **Read only what is asked for.** Take a `channels` argument and a way to stop early (`max_events`); a raw file can be 15 GB. | `midas_scdms` reads past channels it was not asked for. |

### The readout: `config`

`config` is a `goldpan.config.PulseConfig`: how the data were sampled. It has three numbers, and none has a default. Make one by hand:

```python
from goldpan.config import PulseConfig

config = PulseConfig(pretrigger_samples=100, glitch_samples=10, sample_period_s=1e-6)
```

or take it from a registry, if you keep one:

```python
from goldpan import registry

config = registry.load("~/my-registry").readout_config("MY_READOUT")
```

If the environment variable `GOLDPAN_REGISTRY` names the folder, `registry.load()` needs no argument.

**An adapter does not need a registry:** `detector_name`, the channels and `config` are passed to `read`. A registry is a place to keep them so that you do not repeat them; see {doc}`writing-a-registry`.

## 3. The functions

```python
def read(path, *, detector_name, config, ...) -> Events         # required
def iter_chunks(path, *, chunk=256, **kw) -> Iterator[Events]  # optional
def write(events, path) -> None                                # optional
```

`iter_chunks` is optional. It yields the same events as `read`, at most `chunk` at a time, so that a file larger than memory can be processed; `goldsluice run` uses it when it exists. Write it if your files can be large. It must read the file in pieces: reading everything and then slicing gives the right events but saves no memory.

`write` is optional too: it makes a file that `read` reads back.

### A complete `read`

The example reads an ordinary NumPy `.npz` file, which holds several named arrays, with a layout invented for this example:

- one array per channel, shaped `(events, samples)` and named after the channel;
- an optional array `event` (the event numbers);
- an optional number `period_s` (seconds per sample).

So the channels of a file are all of its names except `event` and `period_s`. That is the part to change for your own format: list the channels the way your file records them.

This is the whole `read` of `tests/example_adapter.py`:

```python
from pathlib import Path
from typing import Optional

import numpy as np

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
```

### An `iter_chunks` that reads in pieces

#### How it keeps its place

`iter_chunks` is a Python **generator**: a function with `yield` in it. It does not start over for each piece, and it does not count events to skip.

- Calling `iter_chunks(...)` runs nothing yet.
- Each time the `for` loop wants a piece, the function runs until it reaches `yield`, hands over that `Events`, and **pauses there**.
- For the next piece it carries on from that line. Its variables are still there, and the file is still open at the position where the last read ended, so `f.read(...)` simply gets the next bytes.
- When the function reaches its end, the loop ends.

A small generator shows the order of events:

```python
def pieces():
    print("open the file")
    for start in (0, 4, 8):
        yield start                  # pause here until the next piece is wanted
    print("close the file")

for start in pieces():
    print("process the piece starting at event", start)
```

It prints "open the file", then the three "process" lines one at a time as the pieces are made, then "close the file".

This is the `iter_chunks` of the same example. It needs `import zipfile` and `from numpy.lib import format as npy` besides the imports above. An `.npz` file is a zip file with one member per array, so each array can be read a piece at a time: `_blocks` does that for one array, and `iter_chunks` takes one piece of every channel and builds an `Events` from them. Your format will have its own way of reading the next piece; the shape stays the same.

```python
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
```

Two things are easy to get wrong:

- **Check the arguments before the first `yield`**, as `read` does. (They are checked when the loop asks for the first piece.)
- **Number the events through the whole file.** `Events.from_arrays` numbers from 0 if you give no `event`, which would restart in every piece.

## 4. Test it

Pass your module and a small sample file to the conformance test. It checks that `read` returns an `Events` that satisfies its rules, that `iter_chunks` joined equals `read`, and that `write` then `read` loses nothing (the same keyword arguments are used for every call); it returns the list of checks passed. `config` is the readout of the sample file, made as above:

```python
from goldpan.testing import check_adapter

check_adapter(my_module, "sample.npz", detector_name="TOY", config=config)
```

Then add the tests only you can write: the error messages, a truncated file, a channel that is missing. For data to try the adapter on, `tests/synthetic_series.py` writes one made-up series in idx, SuperCDMS MIDAS, RQ Parquet, RQ ROOT and native Parquet (`python tests/synthetic_series.py OUTDIR`); add a writer for your format there and compare it with the same events.

**Never commit real data.** If you want a test that reads a real file, have it take the file's path from an environment variable and skip when the variable is not set. The SuperCDMS MIDAS tests do this with `GOLDPAN_MIDAS_SAMPLE`.

## 5. Make it available

- **For yourself or your package:** `goldpan.adapters.register("name", my_module)` makes `goldpan.adapters.read(path, format="name", ...)` work. Nothing in `goldpan` changes.
- **As a built-in** (a pull request into `develop` of the goldpan repository, as in its [`CONTRIBUTING.md`](https://github.com/villano-lab/goldpan/blob/develop/CONTRIBUTING.md)): the module `<name>.py` goes in `src/goldpan/adapters/` with a docstring that says what the format is and gives one example call (it becomes a page of the {doc}`reference </reference/index>`); its public functions carry `@status(DONE)`; add it to `_BUILTIN` in `src/goldpan/adapters/__init__.py` (and to the suffix guess, if it has one); tests in `tests/` (`test_goldpan_<name>.py`); a line in its [`CHANGELOG.md`](https://github.com/villano-lab/goldpan/blob/develop/CHANGELOG.md).
- **A new dependency** is imported inside the functions that need it, with an `ImportError` that says what to install (`pip install lz4`), and is listed as an extra in goldpan's `pyproject.toml`.

## 6. Tips for writing an adapter

- **Look at a real file early.** A format's documentation or source rarely shows everything. `midas_scdms` was first written from the source of the library that writes its files, and a real file then showed sections the source did not make obvious: an extra block to read past, events of other kinds, and an end-of-run event that says whether the file is complete.
- **The file's numbers may not mean what their names suggest.** In SuperCDMS MIDAS files, for instance, the serial number of the begin- and end-of-run events is the run number. Check, and write it down in the docstring.
- **Do not guess a missing format feature.** Raise a clear error naming the feature, and add it when a file needs it.
- **Truncated and compressed files are normal.** Test a file cut in half; read compressed files (`.gz`, `.lz4`) as streams.
- **Keep `iter_chunks` a pass over the file**, not one read per chunk; say in the docstring what is known only at the end (`complete`).
