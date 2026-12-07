# Start an analysis repository

`goldpan` holds general machinery only. What belongs to one analysis lives in a folder of its own, the **analysis repository**: where the data are, the channel names, the named datasets, the cuts and their numbers. The rule: if something names a detector, a channel, a quantity or a series, or is a number you tuned, it goes in the analysis repository.

This page makes one from the example in [`examples/analysis-template`](https://github.com/villano-lab/goldpan/tree/develop/examples/analysis-template), whose data are invented. Then {doc}`making-a-dataset` and {doc}`writing-a-cut`.

You need Python 3.12 or newer, Git, and goldpan 0.4 or newer with the ROOT extra:

```bash
python -m pip install "goldpan[root]>=0.4" pytest
```

## 1. Copy the example

```bash
git clone https://github.com/villano-lab/goldpan
```

```bash
cp -r goldpan/examples/analysis-template my-analysis
```

```bash
cd my-analysis
```

## 2. Try it before changing it

Write the invented data (into `~/toy-rq`):

```bash
python make_example_data.py
```

Run the tests of the repository:

```bash
python -m pytest tests -q
```

Then, in Python, started in the same folder:

```python
from goldpan import analysis, rqdata

toy = analysis.load(".")
data = rqdata.load("example_list", toy.cuts.QUIET_RQS, analysis=toy)
keep = toy.cuts.random_triggers(data) & toy.cuts.quiet(data)
print(keep.sum(), "of", toy.cuts.random_triggers(data).sum(), "random triggers are quiet")
```

`analysis.load(".")` reads the analysis repository in the folder you are in (`"."`; a full path such as `"~/my-analysis"` works from anywhere) and returns an object for working with it. `toy` is only a variable name. The call itself reads `analysis.toml` and no data; the object then gives you:

| | |
|---|---|
| `toy.name`, `toy.rq` | the name, and where the files are, the detector number and the channels |
| `toy.datasets()` | the named lists of `datasets.json` |
| `toy.cuts` | your cut functions |
| `toy.registry` | the readouts and detectors of `registry/` |

Passing `analysis=toy` to `rqdata.load` tells it where to look.

`"example_list"` is a **dataset name**, and an arbitrary one: `goldpan` reads nothing into it. `datasets.json` says that it stands for the two series listed in `series_example_list.csv`. Your datasets can be called anything, such as `calibration` or `quiet_week` ({doc}`making-a-dataset`).

The **series names are invented** too. They imitate SuperCDMS names, two digits for the facility, then the date `YYMMDD`, `_` and the time `HHMMSS`, so `99261201_010000` reads as 1 December 2026 at 01:00:00. No data were taken then, and `99` marks them as made up. `goldpan` does not require that form and reads nothing from a name: a series can be called anything made of letters, digits, `_`, `-`, `+` and `.`.

`data` is a dictionary of numpy arrays, one value per event. `P*max` stood for `PAmax`, `PBmax` and `PCmax`, because `analysis.toml` names those channels.

Loading the cuts **runs the code of that folder**, so only load a repository you trust.

## 3. Make it yours

Edit `analysis.toml`:

| Key | What to write |
|---|---|
| `name` | the name of your analysis |
| `requires_goldpan` | the oldest goldpan your analysis works with |
| `series_pattern` | optional: a regular expression for your series names (SuperCDMS: `'\d{8}_\d{4,6}'`, in single quotes), so that a mistyped name is caught |
| `files` under `[rq]` | where your RQ files are, with `{series}` where the series name goes; `*` is allowed, and of several matches the last in name order is read |
| `detector` under `[rq]` | the number `N` of the `zip<N>` tree to read |
| `phonon_channels` under `[rq]` | what `P*` stands for |
| `all_files` under `[rq]` | `true` if a series is split into several files (see below) |

### One file per series, or several

A **series** is a named set of events recorded together. It may be stored in one file or in several, its **dumps**. When several files match the `files` pattern for one series, `goldpan` has to know what they are:

| The matching files are | Example | Set | What is read |
|---|---|---|---|
| copies of the same events, processed again | `..._v1.root`, `..._v2.root` | nothing | the last in name order only |
| dumps, each with its own events | `..._F0001.root`, `..._F0002.root` | `all_files = true` | every file |

Get this right: with dumps and no `all_files`, only the last dump is read and **nothing warns you**. `data.files` shows which files a load used.

Unknown keys are errors, so a misspelled one is caught. If the data are somewhere else on one computer, set `GOLDPAN_RQ_FILES` there instead of editing the file.

Then replace the example datasets ({doc}`making-a-dataset`) and cuts ({doc}`writing-a-cut`), put your readouts and detectors in `registry/` (see `goldpan.registry`; only raw traces need them), rewrite `README.md`, and delete `make_example_data.py`.

## 4. Put it under version control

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

## 5. Use it from anywhere

Name the folder in the call, or set it once in the variable `GOLDPAN_ANALYSIS` and call `analysis.load()` with no argument. Work with one analysis at a time: a folder that differs from the variable is refused.

When a result is worth quoting, tag the repository (`git tag v0.1.0`) and write down the tag and the dataset name with the result.
