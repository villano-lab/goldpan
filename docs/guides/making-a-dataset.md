# Make a dataset

A **dataset** is a named list of series. The name is yours to choose and means nothing to `goldpan`: `first_day` in the example is simply what its two series of 2000-01-01 were called, and `second_day` below is just as arbitrary. A name lets a notebook say `"first_day"` instead of repeating the series, and lets someone else get the same events later. It lives in your analysis repository ({doc}`starting-an-analysis`); the commands below use the example one.

## 1. Write the list

A CSV file with a column `series`, inside the analysis folder. Other columns are yours (the reason, the run, the temperature), and lines that start with `#` are comments. Save this as `series_second_day.csv`:

```text
# The series of 2000-01-02.
series,note
20000102_0100,
```

A series name is eight digits, an underscore and four to six digits.

## 2. Give it a name

In Python, started in the analysis folder:

```python
from goldpan import analysis

toy = analysis.load(".")
toy.make_dataset("second_day", "series_second_day.csv", description="The series of 2000-01-02")
```

This adds an entry to `datasets.json` with the file, the description and today's date. Names use letters, digits, `_`, `+` and `-`. A name that exists is refused.

## 3. Check it

```python
print(list(toy.datasets()))
```

```python
from goldpan import rqdata

data = rqdata.load("second_day", ["EventType"], analysis=toy)
print(len(data["EventType"]), "events; series without a file:", data.skipped)
```

Read the second line of output: a series with no file is **skipped, not an error**, and is listed in `data.skipped`. `data.files` says which file each series came from.

`rqdata.load` keeps what it read in `~/.cache/goldpan`, so the second load is fast. A file that was rewritten is read again.

## 4. Commit it

```bash
git add datasets.json series_second_day.csv
```

```bash
git commit -m "Add the dataset second_day"
```

## Do not change a dataset that was used

Once a result rests on a dataset, leave it as it is. If a series turns out to be bad, make a new name (`second_day_v2`), or release a new version of the repository and say in `CHANGELOG.md` which series left and why. `remove_dataset` takes a name out of `datasets.json` and leaves the CSV.
