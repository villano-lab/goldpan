# Start an analysis repository

`goldpan` holds general machinery only. What belongs to one analysis lives in a folder of its own, the **analysis repository**: where the data are, the channel names, the named datasets, the cuts and their numbers. The rule: if something names a detector, a channel, a quantity or a series, or is a number you tuned, it goes in the analysis repository.

This page makes one from the example in [`examples/analysis-template`](https://github.com/villano-lab/goldpan/tree/develop/examples/analysis-template), whose data are invented. When you have finished it, continue with {doc}`making-a-dataset` and then {doc}`writing-a-cut`.

Three folders appear on this page:

| Folder | What it is | A Git repository? |
|---|---|---|
| `goldpan` | a clone of the library, used only to copy the example from | yes, the library's |
| `my-analysis` | **your analysis repository**: settings, series lists, cuts | yes, from step 5 |
| `toy-rq`, in your home folder | the invented data files | no: data are never committed |

`my-analysis` finds the data through one line of its `analysis.toml`: `files = "~/toy-rq/{series}.root"`.

## 1. Install goldpan

You need Python 3.12 or newer and Git. Install goldpan 0.4 or newer with the ROOT extra:

```bash
python -m pip install "goldpan[root]>=0.4" pytest
```

## 2. Copy the example

```bash
git clone https://github.com/villano-lab/goldpan
```

```bash
cp -r goldpan/examples/analysis-template my-analysis
```

```bash
cd my-analysis
```

## 3. Try it before changing it

Stay in the `my-analysis` folder. Write the invented data (into `~/toy-rq`):

```bash
python make_example_data.py
```

Run the tests of the repository:

```bash
python -m pytest tests -q
```

Then start Python, still in the `my-analysis` folder:

```python
from goldpan import analysis, rqdata

toy = analysis.load(".")
print(toy.list_cuts())
data = rqdata.load("example_list", toy.needs("random_triggers", "quiet"), analysis=toy)
keep = toy.cuts.random_triggers(data) & toy.cuts.quiet(data)
print(keep.sum(), "of", toy.cuts.random_triggers(data).sum(), "random triggers are quiet")
```

`analysis.load(".")` reads the analysis repository in the folder you are in (`"."`; a full path such as `"~/my-analysis"` works from anywhere) and returns an object for working with it. `toy` is only a variable name. The call itself reads `analysis.toml` and no data; the object then gives you:

| | |
|---|---|
| `toy.name`, `toy.rq` | the name, and where the files are and which detector to read |
| `toy.groups` | your channel groups |
| `toy.datasets()` | the named lists of `datasets.json` |
| `toy.cuts` | your cut functions |
| `toy.list_cuts()` | one line per cut: what it does and what it needs |
| `toy.needs(...)` | the quantities to load for the cuts you name |
| `toy.registry` | the readouts and detectors of `registry/` |

Passing `analysis=toy` to `rqdata.load` tells it where to look.

`"example_list"` is a **dataset name**, and an arbitrary one: `goldpan` reads nothing into it. `datasets.json` says that it stands for the two series listed in `series_example_list.csv`. Your datasets can be called anything, such as `calibration` or `quiet_week` ({doc}`making-a-dataset`).

The **series names are invented** too. They follow our working convention: two digits for the place, then the date `YYMMDD`, `_` and the time `HHMMSS`, so `99261201_010000` reads as 1 December 2026 at 01:00:00. No data were taken then, and `99` marks them as made up. `goldpan` does not require that form and reads nothing from a name: a series can be called anything made of letters, digits, `_`, `-`, `+` and `.`.

`data` is a dictionary of numpy arrays, one value per event. The cut `quiet` asked for `C*max`, and `data` holds `CAmax`, `CBmax` and `CCmax`, because `analysis.toml` says that the group `C*` stands for those three channels.

Loading the cuts **runs the code of that folder**, so only load a repository you trust.

## 4. Make it yours

Edit `analysis.toml`:

| Key | What to write |
|---|---|
| `name` | the name of your analysis |
| `requires_goldpan` | the oldest goldpan your analysis works with |
| `series_pattern` | optional: a regular expression for your series names (for our convention `'\d{8}_\d{6}'`, in single quotes), so that a mistyped name is caught |
| `files` under `[rq]` | where your RQ files are, with `{series}` where the series name goes; `*` is allowed, and of several matches the last in name order is read |
| `detector` under `[rq]` | the number `N` of the detector tree to read |
| `all_files` under `[rq]` | `true` if a series is split into several files (see below) |
| `[rq.layout]` | only if the names inside your files differ from the defaults (see below) |
| `[groups]` | shorthands for lists of channels (see below) |

### Channel groups

A group is a name ending in `*` and the list of channels it stands for. Make as many as you like, and a channel may be in several:

```toml
[groups]
"X*"  = ["XA", "XB"]
"XY*" = ["XY1", "XY2"]
```

When you load, `X*max` means `XAmax` and `XBmax`. A group applies where a name **starts** with it. In Python the list is `toy.groups["X*"]`.

### Names inside the files

`goldpan` expects a ROOT file with the trees `rq/events` and `rq/det1` (for detector 1), and the branches `series`, `dump` and `event` in `rq/events`. If your files use other names, say which differ:

```toml
[rq.layout]
directory = "myDir"
detector_tree = "unit{n}"
event = "EventID"
```

### One file per series, or several

A **series** is a named set of events recorded together. It may be stored in one file or in several, its **dumps**. When several files match the `files` pattern for one series, `goldpan` has to know what they are:

| The matching files are | Example | Set | What is read |
|---|---|---|---|
| copies of the same events, processed again | `..._v1.root`, `..._v2.root` | nothing | the last in name order only |
| dumps, each with its own events | `..._F0001.root`, `..._F0002.root` | `all_files = true` | every file |

Get this right: with dumps and no `all_files`, only the last dump is read and **nothing warns you**. `data.files` shows which files a load used.

Unknown keys are errors, so a misspelled one is caught.

`analysis.toml` is shared with everyone who uses the repository. If your data are in a different place on your computer, do not edit it: set the environment variable `GOLDPAN_RQ_FILES` on that computer, for example to `/data/rq/{series}.root`. It overrides `files`.

Then replace the example datasets ({doc}`making-a-dataset`) and cuts ({doc}`writing-a-cut`), put your readouts and detectors in `registry/` (see `goldpan.registry`; only raw traces need them), rewrite `README.md`, and delete `make_example_data.py`.

## 5. Put it under version control

```bash
git init
```

```bash
git add .
```

```bash
git commit -m "Start the analysis from the goldpan example"
```

Give it a home on GitHub or GitLab. **Make it private** if the series lists, the channel names or the cut values are not yours to publish. Never commit data files: the `.gitignore` of the example leaves out `.root` and `.npz` files.

## 6. Use it from anywhere

Name the folder in the call, or set it once in the variable `GOLDPAN_ANALYSIS` and call `analysis.load()` with no argument. If the variable is set and you ask for a different folder, `load` raises an error, so that you do not use the wrong cuts by mistake. Unset the variable to switch analyses.

When a result is worth quoting, tag the repository (`git tag v0.1.0`) and write down the tag and the dataset name with the result.
