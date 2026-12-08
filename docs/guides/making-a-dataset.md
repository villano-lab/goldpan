# Make a dataset

A **series** is a named set of events recorded together, in one file or several ({doc}`starting-an-analysis`). A **dataset** is a named list of series. The name is yours to choose and means nothing to `goldpan`: `example_list` in the example and `another_list` below are arbitrary. A name lets a notebook say `"example_list"` instead of repeating the series, and lets someone else get the same events later. It lives in your analysis repository ({doc}`starting-an-analysis`); the commands below use the example one.

## 1. Write the list

A CSV file with a column `series`, inside the analysis folder. Other columns are yours (the reason, the run, the temperature), and lines that start with `#` are comments. Save this as `series_another_list.csv`:

```text
# One more invented series.
series,note
99261202_010000,
```

A series name is made of letters, digits, `_`, `-`, `+` and `.`, whatever your experiment uses; an analysis may demand a form with `series_pattern` ({doc}`starting-an-analysis`). This one is invented, like those of the example.

## 2. Give it a name

In Python, started in the analysis folder:

```python
from goldpan import analysis

toy = analysis.load(".")
toy.make_dataset("another_list", "series_another_list.csv", description="One more invented series")
```

This adds an entry to `datasets.json` with the file, the description and today's date. Names use letters, digits, `_`, `+` and `-`. A name that exists is refused.

## 3. Check it

```python
print(list(toy.datasets()))
```

```python
from goldpan import rqdata

data = rqdata.load("another_list", ["trigger_type"], analysis=toy)
print(len(data["trigger_type"]), "events; series without a file:", data.skipped)
```

Read the second line of output: a series of a dataset with no file is **skipped, not an error**, and is listed in `data.skipped`. (A single name given to `load`, with no dataset and no file of that name, is an error.) `data.files` says which file each series came from.

`rqdata.load` keeps what it read in `~/.cache/goldpan`, so the second load is fast. A file that was rewritten is read again.

## 4. Commit it

```bash
git add datasets.json series_another_list.csv
```

```bash
git commit -m "Add the dataset another_list"
```

## Do not change a dataset that was used

Once a result rests on a dataset, leave it as it is. If a series turns out to be bad, make a new name (`another_list_v2`), or release a new version of the repository and say in `CHANGELOG.md` which series left and why. `remove_dataset` takes a name out of `datasets.json` and leaves the CSV.
