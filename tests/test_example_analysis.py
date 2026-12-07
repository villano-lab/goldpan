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
    data = rqdata.load("first_day", toy.cuts.QUIET_RQS, analysis=toy, verbose=False)
    assert len(data["EventType"]) == 2000 and data.skipped == () and "PCstd" in data
    randoms = toy.cuts.random_triggers(data)
    keep = randoms & toy.cuts.quiet(data)
    assert 0.8 < keep.sum() / randoms.sum() < 0.95               # about one random in ten has pile-up
    assert not toy.cuts.quiet(data)[~randoms].any()              # physics triggers all have a pulse


def test_register_a_second_dataset(toy):
    (toy.folder / "series_second_day.csv").write_text("series\n20000102_0100\n", encoding="utf-8")
    toy.make_dataset("second_day", "series_second_day.csv", description="the series of 2000-01-02")
    assert list(toy.datasets()) == ["first_day", "second_day"]
    data = rqdata.load("second_day", ["EventType"], analysis=toy, verbose=False)
    assert len(data["EventType"]) == 1000 and set(np.unique(data["series"])) == {"20000102_0100"}


def test_the_registry_of_the_template_loads(toy):
    assert toy.registry.readout_config("TOY").sample_period_s == 1e-6
