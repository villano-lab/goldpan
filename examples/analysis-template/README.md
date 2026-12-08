# toy: an example analysis repository

A copy of this folder is the start of an analysis repository for [goldpan](https://villano-lab.github.io/goldpan/). Everything in it
is invented. Follow the guide [Start an analysis repository](https://villano-lab.github.io/goldpan/guides/starting-an-analysis.html),
then rewrite this page: what the analysis is, who looks after it, which goldpan version it needs and how to run its tests.

| File | What it holds |
|---|---|
| `analysis.toml` | the name, where the RQ files are, the detector number, the channel groups |
| `datasets.json` and the `.csv` files | named lists of series |
| `cuts/` | the cut functions, their numbers and where each number came from |
| `registry/` | readouts and detectors |
| `tests/` | every cut on small made-up arrays |
| `make_example_data.py` | invented data for the guides; delete it later |
