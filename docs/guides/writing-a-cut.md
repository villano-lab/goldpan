# Write and test a cut

A **cut** is a plain Python function: data in, one boolean per event out, `True` for an event to keep. It lives in `cuts/` of your analysis repository ({doc}`starting-an-analysis`), with its numbers and where they came from. The general logic (ratios, bands, pile-up) is in `goldpan.rq_cuts`; the channels and the numbers are yours.

## 1. Look at the data first

Choose the numbers from a dataset you can name. For the example analysis, started in its folder:

```python
import numpy as np
from goldpan import analysis, rq_cuts, rqdata

toy = analysis.load(".")
data = rqdata.load("example_list", toy.needs("random_triggers", "quiet"), analysis=toy)
ratios = rq_cuts.log_ratios(data, toy.groups["C*"])
randoms = toy.cuts.random_triggers(data)
counts, edges = np.histogram(ratios["CA"][randoms], bins=40, range=(0, 2))
```

`ratios["CA"]` is `log10(max / std)` of channel `CA`. Plotted (for example `plt.stairs(counts, edges)` with matplotlib), the random triggers show a narrow noise peak, a gap, and a few events with pulses far above it.

`log_ratios` takes `<channel>max` and `<channel>std` to be in the same unit. If yours are not, say what brings `max` into the unit of `std`: for `max` in microamps and `std` in amps, `max_scale=1e-6`.

## 2. Write the function

In `cuts/randoms.py`, next to the others:

```python
# Where the number comes from: CA histogram of random triggers, dataset example_list, 2026-12-03.
CA_LIMIT = 0.75


@cut(needs=["CAmax", "CAstd"])
def quiet_ca(data):
    """True where channel CA has no pulse."""
    ratios = rq_cuts.log_ratios(data, ["CA"])
    return ratios["CA"] < CA_LIMIT
```

Then add its name to the `from .randoms import ...` line of `cuts/__init__.py`.

`@cut` marks the function as a cut and says which quantities it reads (a group such as `C*max` is allowed). The file imports it with `from goldpan.analysis import cut`. Two things follow from the mark:

- `toy.list_cuts()` lists every cut with the first line of its description and what it needs.
- `toy.needs("quiet_ca", "random_triggers")` gives the quantities to load for those cuts, and `toy.needs()` for all of them.

Keep to these:

| Rule | Why |
|---|---|
| Return one boolean per event, `True` = keep. A function that flags bad events says so in its name and docstring. | Cuts combine with `&`; a reversed one is easy to miss. |
| One thing per cut. `quiet` does not look at `trigger_type`; `random_triggers` does. | Each can be tested and counted alone. |
| Say where every number came from: notebook, dataset name, date. | Otherwise nobody can redo or question it. |
| Mark it with `@cut` and list everything it reads in `needs`. | The caller loads the right quantities. |
| Start the docstring with one line that says what is kept. | It is what `list_cuts` shows. |
| Decide what a missing value means. A comparison with `NaN` is `False`, so `quiet_ca` removes such events; `goldpan.rq_cuts.loose_randoms` skips the channel instead. | A channel that was not read out must not silently decide the result. |

## 3. Test it on made-up events

A test needs no data: make a few events whose answer you know. Add to `tests/test_analysis.py`:

```python
def test_quiet_ca(toy):
    data = events([0.55, 1.50], toy.groups["C*"])      # noise, a pulse
    assert toy.cuts.quiet_ca(data).tolist() == [True, False]
```

The example's test `test_every_cut_says_what_it_needs` lists the cuts by name: add `quiet_ca` to it, first in the list.

```bash
python -m pytest tests -q
```

## 4. Look at what it removes

```python
from goldpan import analysis, rqdata          # in a new Python session, to read the changed file

toy = analysis.load(".")
data = rqdata.load("example_list", toy.needs("random_triggers", "quiet_ca"), analysis=toy)
randoms = toy.cuts.random_triggers(data)
keep = toy.cuts.quiet_ca(data)
print(f"{(keep & randoms).sum()} of {randoms.sum()} random triggers kept")
```

A test shows that the function does what you meant; only the data show that you meant the right thing. Plot some of the removed events before using the cut.

## 5. Commit it

Write a line in `CHANGELOG.md`, then:

```bash
git add cuts tests CHANGELOG.md
```

```bash
git commit -m "Add the cut quiet_ca"
```

If a number changes after a result used it, say so in `CHANGELOG.md` and release a new version.
