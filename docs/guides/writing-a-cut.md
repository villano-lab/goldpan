# Write and test a cut

A **cut** is a plain Python function: data in, one boolean per event out, `True` for an event to keep. It lives in `cuts/` of your analysis repository ({doc}`starting-an-analysis`), with its numbers and where they came from. The general logic (ratios, bands, pile-up) is in `goldpan.rq_cuts`; the channels and the numbers are yours.

## 1. Look at the data first

Choose the numbers from a dataset you can name. For the example analysis, started in its folder:

```python
import numpy as np
from goldpan import analysis, rq_cuts, rqdata

toy = analysis.load(".")
data = rqdata.load("example_list", toy.cuts.QUIET_RQS, analysis=toy)
ratios = rq_cuts.phonon_log_ratios(data, toy.rq.phonon_channels)
randoms = data["EventType"] == 2
counts, edges = np.histogram(ratios["PA"][randoms], bins=40, range=(0, 2))
```

`ratios["PA"]` is `log10(max / std)` of channel `PA`. Plotted (for example `plt.stairs(counts, edges)` with matplotlib), the random triggers show a narrow noise peak, a gap, and a few events with pulses far above it.

`phonon_log_ratios` expects `<channel>max` in **microamps** and `<channel>std` in **amps**, the units of the RQ files it was written for. If yours differ, compute the ratio yourself.

## 2. Write the function

In `cuts/randoms.py`, next to the others:

```python
# Where the number comes from: PA histogram of random triggers, dataset example_list, 2026-12-03.
PA_LIMIT = 0.75


def quiet_pa(data):
    """True where channel PA has no pulse."""
    ratios = rq_cuts.phonon_log_ratios(data, ["PA"])
    return ratios["PA"] < PA_LIMIT
```

Then add its name to the `from .randoms import ...` line of `cuts/__init__.py`.

Keep to these:

| Rule | Why |
|---|---|
| Return one boolean per event, `True` = keep. A function that flags bad events says so in its name and docstring. | Cuts combine with `&`; a reversed one is easy to miss. |
| One thing per cut. `quiet` does not look at `EventType`; `random_triggers` does. | Each can be tested and counted alone. |
| Say where every number came from: notebook, dataset name, date. | Otherwise nobody can redo or question it. |
| Write down what the cut needs (`QUIET_RQS`). | The caller loads the right quantities. |
| Decide what a missing value means. A comparison with `NaN` is `False`, so `quiet_pa` removes such events; `goldpan.rq_cuts.loose_randoms` skips the channel instead. | A channel that was not read out must not silently decide the result. |

## 3. Test it on made-up events

A test needs no data: make a few events whose answer you know. Add to `tests/test_analysis.py`:

```python
def test_quiet_pa(toy):
    data = events([0.55, 1.50], toy.rq.phonon_channels)      # noise, a pulse
    assert toy.cuts.quiet_pa(data).tolist() == [True, False]
```

```bash
python -m pytest tests -q
```

## 4. Look at what it removes

```python
from goldpan import analysis, rqdata          # in a new Python session, to read the changed file

toy = analysis.load(".")
data = rqdata.load("example_list", toy.cuts.QUIET_RQS, analysis=toy)
randoms = data["EventType"] == 2
keep = toy.cuts.quiet_pa(data)
print(f"{(keep & randoms).sum()} of {randoms.sum()} random triggers kept")
```

A test shows that the function does what you meant; only the data show that you meant the right thing. Plot some of the removed events before using the cut.

## 5. Commit it

Write a line in `CHANGELOG.md`, then:

```bash
git add cuts tests CHANGELOG.md
```

```bash
git commit -m "Add the cut quiet_pa"
```

If a number changes after a result used it, say so in `CHANGELOG.md` and release a new version.
