"""The example analysis (`examples/analysis-template`) works as the guides say: copy it, make its invented data, load a dataset,
apply the cuts, register a second dataset."""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from goldpan import analysis, rqdata

pytest.importorskip("uproot")
TEMPLATE = Path(__file__).resolve().parent.parent / "examples" / "analysis-template"
pytestmark = pytest.mark.filterwarnings("ignore:.*needs goldpan")


@pytest.fixture()
def toy(tmp_path, monkeypatch):
    for name in ("GOLDPAN_ANALYSIS", "GOLDPAN_REGISTRY", "GOLDPAN_RQ_DETECTOR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GOLDPAN_CACHE", str(tmp_path / "cache"))
    folder = tmp_path / "my-analysis"
    shutil.copytree(TEMPLATE, folder, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    subprocess.run([sys.executable, str(folder / "make_example_data.py"), str(tmp_path / "rq")], check=True)
    monkeypatch.setenv("GOLDPAN_RQ_FILES", str(tmp_path / "rq" / "{series}.root"))
    return analysis.load(folder)


def test_load_a_dataset_and_cut_it(toy):
    data = rqdata.load("example_list", toy.needs("random_triggers", "quiet"), analysis=toy, verbose=False)
    assert len(data["trigger_type"]) == 2000 and data.skipped == () and "CCstd" in data
    randoms = toy.cuts.random_triggers(data)
    keep = randoms & toy.cuts.quiet(data)
    assert 0.8 < keep.sum() / randoms.sum() < 0.95               # about one random in ten has pile-up
    assert not toy.cuts.quiet(data)[~randoms].any()              # physics triggers all have a pulse


def test_register_another_dataset(toy):
    (toy.folder / "series_another_list.csv").write_text("series\n99261202_010000\n", encoding="utf-8")
    toy.make_dataset("another_list", "series_another_list.csv", description="one more invented series")
    assert list(toy.datasets()) == ["another_list", "example_list"]
    data = rqdata.load("another_list", ["trigger_type"], analysis=toy, verbose=False)
    assert len(data["trigger_type"]) == 1000 and set(np.unique(data["series"])) == {"99261202_010000"}


def test_the_cut_of_the_guide_works(toy):
    """The function that *Write and test a cut* tells the reader to add, taken from the page itself."""
    guide = (TEMPLATE.parent.parent / "docs" / "guides" / "writing-a-cut.md").read_text(encoding="utf-8")
    snippet = guide.split("In `cuts/randoms.py`, next to the others:")[1].split("```python\n")[1].split("```")[0]
    with open(toy.folder / "cuts" / "randoms.py", "a", encoding="utf-8") as f:
        f.write("\n\n" + snippet)
    init = toy.folder / "cuts" / "__init__.py"
    init.write_text(init.read_text(encoding="utf-8").replace("import quiet,", "import quiet, quiet_ca,"), encoding="utf-8")
    assert [c.name for c in toy.list_cuts()] == ["quiet", "quiet_ca", "random_triggers"]
    data = rqdata.load("example_list", toy.needs("random_triggers", "quiet_ca"), analysis=toy, verbose=False)
    randoms = toy.cuts.random_triggers(data)
    assert 0.8 < (toy.cuts.quiet_ca(data) & randoms).sum() / randoms.sum() <= 1


def test_the_registry_of_the_template_loads(toy):
    assert toy.registry.readout_config("TOY").sample_period_s == 1e-6
