"""The RQs of a whole list of series at once, as numpy arrays, with an on-disk cache: the second read is fast.

The call is that of the collaboration's `rqdata`, so that an analysis can move over with its lines unchanged::

    from goldpan.rqdata import load

    RQS = ["trigger_type", "C*max", "C*std"]
    data = load("24260424_145101", RQS, groups={"C*": ["CA", "CB"]})   # a series name, a list of them, or a CSV with a `series` column
    data["CAmax"]                                              # one numpy array over every event of every series
    data["series"]                                              # which series each row came from (also "dump" and "event")
    data.files                                                  # series -> the file that was read

Each branch comes back as one array with the rows of the files one after the other. A branch name is looked up in the event tree
first, then in the tree of the detector; a branch a file does not have is filled with NaN for that file; a name with `*`, `?` or
`[` is a pattern (see `goldpan.adapters.rq_root.read`, which does the reading). The names of the trees and key branches are a
`goldpan.adapters.rq_root.Layout` (`layout=`, or `[rq.layout]` of an analysis).

**Channel groups.** A group is a shorthand ending in `*` for a list of channels, as many as you like: with
`groups={"C*": ["CA", "CB"]}`, `C*max` means `CAmax` and `CBmax`. A group is expanded where a name **starts** with it, before the
pattern rule above; none is built in. Analyses declare them in `[groups]` of `analysis.toml`.

**Where the files are is not in this library.** Say it once, in the environment, and the call above needs nothing more:

* `GOLDPAN_RQ_FILES` (or `files=` in the call): a pattern with `{series}` in it, for example
  `"/data/R*/Processed/Prompt/*/Submerged/*_{series}.root"`; of the files that match, the last in name order is read (a series
  with one file per dump, like Run 76, is `files="/data/{series}_F*.root"` with `all_files=True`: every match is read, in name order);
* `GOLDPAN_RQ_DETECTOR` (or `detector=`): the number `N` of the detector tree.

**A series** is a named set of events recorded together. It may be stored in one file or in several (its dumps). When several
files match a series, `load` reads only the last in name order, which is right for copies of the same events (processed again) and
wrong for dumps: for dumps say `all_files=True`, or `all_files = true` under `[rq]` of an analysis.

**Series names.** A series is any simple name: letters, digits, `_`, `-`, `+` and `.`, starting with a letter or a digit, and not
ending in `.csv`. How an experiment writes its names is not in this library: an analysis repository may declare a
`series_pattern` (see `goldpan.analysis`), and then a name that does not fit is an error. A **single** name for which there is no
file is an error too, because it is more likely a typing mistake than a missing series; in a list or a CSV a series with no file is
skipped and listed in `data.skipped`. (The readers of single files, `goldpan.adapters.rq_root` and `midas`, can take the series
from a file name written like `24260424_145101`; give them `series=` for any other naming.)

**Parquet output of goldsluice, and a dataset definition.** The same call reads processed Parquet: `files` ending in `.parquet`
(`"~/goldsluice-output/r76/NAI-S2/{series}_*.parquet"`, with `all_files=True`), or `format = "parquet"` under `[rq]` of an analysis,
or `format="parquet"` in the call. Only the quantities are read, and only the columns asked for. A column is called what it was
written as (`CA_adc_max`; a nested record of format 1, `CA: {adc_max}`, is read as `CA_adc_max`), and groups work on these names
(`C*_adc_max`). `load(series, rqs, definition="r76.dataset.toml")` reads the output of a dataset definition, whatever its format, and adds
its run metadata (`metadata=False` leaves it out). There is no detector number for Parquet. Every source gives an `RQData` (`goldpan.data`).

**The cache.** `load` saves what it read in `$GOLDPAN_CACHE/rqdata` (default `~/.cache/goldpan/rqdata`, a folder of your own, never
inside a repository). A later `load` of the same files reuses any cached read that contains all the branches asked for, so asking
for fewer RQs than before costs nothing; `refresh=True` reads again and `cache=False` neither reads nor writes the cache. Unlike a
cache keyed on file names, this one is keyed on the *state* of the files (size and modification time) and on the version of
goldpan: a file that was rewritten is read again, never served from an old entry. Entries are written to a temporary file and
renamed, so a reader never sees half of one. `cache_info()` lists them and `cache_clear()` removes them.
"""
import csv
import hashlib
import importlib.metadata
import json
import os
import re
import time
from dataclasses import asdict
from glob import glob
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence, Union

import numpy as np

from .data import RQData                                 # the one structure for RQs (re-exported here)

from .status import DONE, status

ENV_CACHE = "GOLDPAN_CACHE"
ENV_FILES = "GOLDPAN_RQ_FILES"
ENV_DETECTOR = "GOLDPAN_RQ_DETECTOR"

SERIES_NAME = re.compile(r"^(?!.*\.[cC][sS][vV]$)[A-Za-z0-9][A-Za-z0-9_.+-]*$")
"""What any series name looks like: no path separators, spaces or wildcards. An analysis can narrow it (`series_pattern`)."""
PHONON_CHANNELS = ["PAS1", "PAS2", "PBS1", "PBS2", "PCS1", "PCS2", "PDS1", "PDS2", "PES1", "PES2", "PFS1", "PFS2"]
"""The twelve phonon channels of Z7, in RQ naming, kept for existing code: nothing uses it unless you pass it as a group."""
META_COLUMNS = ("series", "dump", "event")


def _goldpan_version() -> str:
    try:
        return importlib.metadata.version("goldpan")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


@status(DONE)
def cache_dir() -> str:
    """The folder of the RQ cache: `$GOLDPAN_CACHE/rqdata`, by default `~/.cache/goldpan/rqdata`."""
    root = os.environ.get(ENV_CACHE) or os.path.join("~", ".cache", "goldpan")
    return os.path.join(os.path.expanduser(root), "rqdata")


def _read_csv(path) -> list:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def _is_series(name: str, pattern: Optional[str] = None) -> bool:
    """Whether `name` can be a series name, and fits the whole of `pattern` if one is declared."""
    return bool(SERIES_NAME.match(name)) and (pattern is None or re.fullmatch(pattern, name) is not None)


def _check_series(names, pattern: Optional[str]) -> list:
    bad = [s for s in names if not _is_series(s, pattern)]
    if bad:
        wanted = f" (the series_pattern is {pattern!r})" if pattern else ""
        raise ValueError(f"not series names{wanted}: {bad[:5]}")
    return names


@status(DONE)
def series_list(dataset, pattern: Optional[str] = None) -> list:
    """The series names of `dataset`: the path of a CSV with a `series` column (lines starting with `#` are skipped), a series
    name, or a list of them. A string that is a file is read as a CSV. `pattern`: a regular expression that every name must fit
    as a whole, as an analysis declares it (`series_pattern`); without it any simple name will do (`SERIES_NAME`)."""
    if isinstance(dataset, (str, Path)):
        path = Path(dataset).expanduser()
        if path.is_file():
            rows = _read_csv(path)
            if not rows or "series" not in rows[0]:
                raise ValueError(f"{path} has no `series` column")
            names = [r["series"].strip() for r in rows if r.get("series", "").strip()]
            return names if pattern is None else _check_series(names, pattern)
        if isinstance(dataset, str) and _is_series(dataset, pattern):
            return [dataset]
        wanted = f" that fits the series_pattern {pattern!r}" if pattern else ""
        raise ValueError(f"{str(dataset)!r} is neither a series name{wanted} nor a CSV file with a `series` column")
    return _check_series([str(s) for s in dataset], pattern)


@status(DONE)
def find_file(series: str, files: Union[str, Callable, None] = None) -> Optional[str]:
    """The file of `series`: `files` is a pattern with `{series}` in it (default: `$GOLDPAN_RQ_FILES`), or a function of the series
    name that returns a path or `None`. Of several matches the last in name order is taken. `None` if there is no file."""
    if callable(files):
        found = files(series)
        return None if found is None else str(found)
    pattern = files or os.environ.get(ENV_FILES)
    if not pattern:
        raise ValueError(f"say where the RQ files are: files=\"<pattern with {{series}}>\" or the environment variable {ENV_FILES}")
    if "{series}" not in pattern:
        raise ValueError(f"the pattern for the RQ files must contain {{series}}, got {pattern!r}")
    hits = sorted(glob(os.path.expanduser(pattern.replace("{series}", series))))
    return hits[-1] if hits else None


@status(DONE)
def find_files(series: str, files: Union[str, Callable, None] = None) -> list:
    """Every file of `series`, in name order: the matches of the pattern `files` (default: `$GOLDPAN_RQ_FILES`), or what the function
    `files(series)` returns (a path, a list of paths or `None`). The empty list if there is none. For a series that is stored as
    many files, such as the dumps of Run 76."""
    if callable(files):
        found = files(series)
        return [] if found is None else ([str(f) for f in found] if isinstance(found, (list, tuple)) else [str(found)])
    pattern = files or os.environ.get(ENV_FILES)
    if not pattern:
        raise ValueError(f"say where the RQ files are: files=\"<pattern with {{series}}>\" or the environment variable {ENV_FILES}")
    if "{series}" not in pattern:
        raise ValueError(f"the pattern for the RQ files must contain {{series}}, got {pattern!r}")
    return sorted(glob(os.path.expanduser(pattern.replace("{series}", series))))


@status(DONE)
def expand_branches(rqs: Sequence[str], phonon_channels: Optional[Sequence[str]] = None, groups: Optional[Mapping] = None) -> list:
    """`rqs` with every name that starts with a group replaced by one name per channel of the group (`C*max` -> `CAmax`, ...),
    each name once, in order. `groups`: shorthand ending in `*` -> channels. `phonon_channels` is the older way to say
    `groups={"P*": [...]}`."""
    table = dict(groups or {})
    if phonon_channels is not None:
        table["P*"] = phonon_channels
    for group in table:
        if not (group.endswith("*") and len(group) > 1):
            raise ValueError(f"a group is a name ending in *, like \"C*\", not {group!r}")
    out = []
    for name in rqs:
        hit = max((g for g in table if name.startswith(g)), key=len, default=None)
        names = [name] if hit is None else [ch + name[len(hit):] for ch in table[hit]]
        out += [n for n in names if n not in out]
    return out


def _detector(detector) -> int:
    if detector is None:
        detector = os.environ.get(ENV_DETECTOR)
    if detector is None or str(detector).strip() == "":
        raise ValueError(f"say which detector tree to read: detector=N or the environment variable {ENV_DETECTOR}")
    try:
        return int(detector)
    except ValueError:
        raise ValueError(f"the detector must be a whole number, got {detector!r}") from None


def _stamp(path: str) -> list:
    st = os.stat(path)
    return [os.path.abspath(path), st.st_size, st.st_mtime_ns]


def _fileset_key(dataset, files: dict, detector: Optional[int], layout, format: str = "root") -> str:   # files: series -> the stamp(s) of its file(s)
    what = [detector, asdict(layout), sorted(files.items()), _goldpan_version()] + ([format] if format != "root" else [])
    h = hashlib.sha1(json.dumps(what).encode()).hexdigest()[:10]
    name = "custom"
    if isinstance(dataset, (str, Path)):
        p = Path(dataset)
        name = p.stem if p.suffix.lower() == ".csv" else p.name
    return f"{re.sub(r'[^A-Za-z0-9_.+-]', '_', name)}_{f'det{detector}' if format == 'root' else 'parquet'}_{h}"


def _cache_lookup(prefix: str, requested: list) -> Optional[str]:
    for p in sorted(glob(os.path.join(cache_dir(), prefix + "_*.npz"))):
        try:
            with np.load(p) as z:
                if set(requested) <= set(z["__requested__"].tolist()):
                    return p
        except (OSError, ValueError, KeyError):
            continue                                                  # a damaged entry is ignored (and replaced by the next write)
    return None


def _read_files(files: dict, requested: list, detector, layout, fmt: str = "root") -> RQData:
    """The RQs of the files of every series (`files`: series -> a path or a list of paths) as one `RQData`."""
    parts = []
    for series, path in files.items():
        if fmt == "parquet":
            from .adapters import parquet                              # reads only the columns asked for
            pieces = [parquet.read_rq(p, requested, detector=detector) for p in (path if isinstance(path, list) else [path])]
            parts.append(pieces[0] if len(pieces) == 1 else RQData.concatenate(*pieces))
        else:
            from .adapters import rq_root                              # needs uproot
            parts.append(rq_root.read(path, detector=detector, branches=requested, series=series, layout=layout))   # path: a file or a list of files
    return RQData.concatenate(*parts) if parts else RQData()


def _from_definition(path, detector, layout, metadata: bool):
    """`(files, all_files, format, detector, layout, run metadata)` that read the output of the dataset definition `path`."""
    from .dataset import load as load_definition, output_status
    import warnings
    spec = load_definition(path)
    out = spec.output
    state = output_status(out)
    if state is not None and state.get("state") != "complete":
        warnings.warn(f"{out}: the last `goldsluice run` did not finish (state {state.get('state')!r}, started {state.get('started')}): "
                      f"the output may be incomplete. Run `python -m goldsluice run {spec.path}` again to finish it", stacklevel=3)
    meta = spec.run_metadata() if metadata else None
    if spec.output_format == "root":
        return (str(out / "{series}_*.root"), True, "root", spec.root_detector if detector is None else detector,
                spec.root_layout if layout is None else layout, meta)
    names = {s.detector for s in spec.sources}
    stream = detector if detector is not None else (next(iter(names)) if len(names) == 1 else None)
    if stream is None:
        raise ValueError(f"{spec.path} has several detectors {sorted(names)}: pass detector=<name>")
    return str(out / str(stream) / "{series}_*.parquet"), True, "parquet", stream, layout, meta


@status(DONE)
def load(dataset, rqs: Sequence[str], detector: Union[int, str, None] = None, cache: bool = True, refresh: bool = False,
         verbose: bool = True, files: Union[str, Callable, None] = None, phonon_channels: Optional[Sequence[str]] = None,
         all_files: Optional[bool] = None, analysis=None, groups: Optional[Mapping] = None, layout=None,
         format: Optional[str] = None, definition=None, metadata: bool = True) -> RQData:
    """All the requested RQs of every series of `dataset`, concatenated (see the module documentation).

    `dataset`: a series name, a list of series names, or the path of a CSV with a `series` column. A single name with no file
    raises `ValueError` (see *Series names* above). `rqs`: branch names, patterns
    and group names. `groups`, `layout`: see the module documentation (`phonon_channels` is the older spelling of the group `P*`).
    `format`: `"root"` or `"parquet"` (default: what the analysis says under `[rq] format`, else `"parquet"` if `files` ends in `.parquet`,
    else `"root"`). `definition`: the path of a dataset definition (`goldpan.dataset`): its output, whatever the format, is read in place of
    `files`, and its run metadata is added unless `metadata=False`.
    `detector`: the number `N` of the detector tree (default `$GOLDPAN_RQ_DETECTOR`; for Parquet the name of the detector's folder, if there are several). `files`: where the files
    are (default `$GOLDPAN_RQ_FILES`), see `find_file`. `cache=False` bypasses the cache and `refresh=True` reads again and
    replaces the entry. `all_files=True` reads every file that matches a series (its dumps, in name order) instead of the last one
    (default: what the analysis says, else the last one); `data.files` then maps each series to a list of files. Series with no file are skipped and listed in `data.skipped`.

    `analysis`: an analysis repository (`goldpan.analysis.load`). `dataset` may then also be the name of one of its datasets, and
    its `analysis.toml` supplies `series_pattern`, the groups, the layout, `all_files`, and `files` and `detector` where neither the call nor the environment does."""
    t0 = time.time()
    listed, series_pattern, named = dataset, None, False
    if analysis is not None:
        series_pattern = analysis.series_pattern
        all_files = all_files if all_files is not None else analysis.rq.all_files
        if isinstance(dataset, str) and dataset in analysis.datasets():
            listed, named = analysis.dataset(dataset), True
        groups = {**analysis.groups, **(groups or {})}
        layout = layout if layout is not None else analysis.rq.layout
        files = files if files is not None else (os.environ.get(ENV_FILES) or analysis.rq.files)
        detector = detector if detector is not None else (os.environ.get(ENV_DETECTOR) or analysis.rq.detector)
        format = format if format is not None else analysis.rq.format
    from .adapters.rq_root import as_layout
    run_metadata = None
    if definition is not None:
        files, all_files, format, detector, layout, run_metadata = _from_definition(definition, detector, layout, metadata)
    layout = as_layout(layout)
    requested = expand_branches(rqs, phonon_channels, groups)
    if format is None:
        format = "parquet" if isinstance(files, str) and files.endswith(".parquet") else "root"
    if format not in ("root", "parquet"):
        raise ValueError(f"format must be \"root\" or \"parquet\", not {format!r}")
    detector = _detector(detector) if format == "root" else (None if detector is None else str(detector))
    found, skipped = {}, []
    single = not named and isinstance(listed, str) and not Path(listed).expanduser().is_file()
    for series in series_list(listed, series_pattern):
        if all_files:
            path = find_files(series, files) or None
        else:
            path = find_file(series, files)
        (skipped.append(series) if path is None else found.__setitem__(series, path))
    if single and not found:
        datasets = f"no dataset {listed!r} in {analysis.name} (datasets: {sorted(analysis.datasets())}), and " if analysis is not None else ""
        raise ValueError(f"{datasets}no file for a series {listed!r}: check the spelling, the pattern "
                         f"{files or os.environ.get(ENV_FILES)!r} and that the disk is visible")
    stamps = {s: ([_stamp(f) for f in p] if isinstance(p, list) else _stamp(p)) for s, p in found.items()}
    prefix = _fileset_key(dataset, stamps, detector if format == "root" else None, layout, format)

    out = RQData()
    hit = None if (refresh or not cache) else _cache_lookup(prefix, requested)
    if hit:
        with np.load(hit) as z:
            for name in z["__fields__"].tolist():
                out[name] = z[name]
    else:
        data = _read_files(found, requested, detector, layout, format) if found else {}
        out.update(data)
        for name in META_COLUMNS:
            out.setdefault(name, np.array([], dtype=str if name != "event" else np.int64))
        if cache and found:
            os.makedirs(cache_dir(), exist_ok=True)
            key = hashlib.sha1(",".join(sorted(requested)).encode()).hexdigest()[:10]
            path = os.path.join(cache_dir(), f"{prefix}_{key}.npz")
            tmp = f"{path}.{os.getpid()}.tmp"                          # write, then rename: a reader never sees a partial file
            with open(tmp, "wb") as fh:
                np.savez(fh, __requested__=np.array(requested), __fields__=np.array(list(out)), **out)
            os.replace(tmp, path)
    if run_metadata is not None and found:
        out = out.with_metadata(run_metadata)
    out.skipped, out.files, out.dataset = tuple(skipped), dict(found), dataset
    if verbose:
        if not found:
            print(f"{dataset}: no RQ files found -- is the pattern {files or os.environ.get(ENV_FILES)!r} right and the disk visible?")
        else:
            n_ev = len(out["series"])
            src = f"cache {os.path.basename(hit)}" if hit else "the RQ files"
            n_files = sum(len(p) if isinstance(p, list) else 1 for p in found.values())
            print(f"{dataset}: {len(found)} series ({n_files} files), {n_ev} events, {len(requested)} branches from {src} in {time.time() - t0:.1f} s"
                  + (f"; {len(skipped)} series with no file skipped" if skipped else ""))
    return out


@status(DONE)
def cache_info(verbose: bool = True) -> list:
    """The entries of the RQ cache as a list of `{"file", "bytes", "modified"}` (newest first); prints a summary unless
    `verbose=False`."""
    rows = []
    for p in glob(os.path.join(cache_dir(), "*.npz")):
        st = os.stat(p)
        rows.append({"file": os.path.basename(p), "bytes": st.st_size, "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime))})
    rows.sort(key=lambda r: r["modified"], reverse=True)
    if verbose:
        print(f"{cache_dir()}: {len(rows)} entries, {sum(r['bytes'] for r in rows) / 1e6:.1f} MB")
    return rows


@status(DONE)
def cache_clear() -> int:
    """Delete every entry of the RQ cache; returns how many there were."""
    n = 0
    for p in glob(os.path.join(cache_dir(), "*.npz")) + glob(os.path.join(cache_dir(), "*.tmp")):
        os.remove(p)
        n += 1
    return n
