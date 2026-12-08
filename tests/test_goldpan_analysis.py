"""goldpan.analysis: an analysis repository (manifest, named datasets, cuts, registry) and its use by `rqdata.load`. Everything
in these folders is made up."""
import json

import numpy as np
import pytest

from goldpan import analysis, registry

SERIES = ("24260424_145101", "24260618_202553")

READOUT = """format_version = 1
[readouts.TOY]
pretrigger_samples = 100
glitch_samples = 2
sample_period_s = 1e-6
status = "inferred"
evidence = "made up for a test"
"""


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in ("GOLDPAN_ANALYSIS", "GOLDPAN_REGISTRY", "GOLDPAN_RQ_FILES", "GOLDPAN_RQ_DETECTOR"):
        monkeypatch.delenv(name, raising=False)


def make_repo(folder, manifest="", cuts="LIMIT = 1.0\ndef big(data):\n    return data['x'] > LIMIT\n"):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "analysis.toml").write_text('format_version = 1\nname = "toy"\n' + manifest, encoding="utf-8")
    (folder / "list.csv").write_text("# made up\nseries,fridge_run\n" + "".join(f"{s},4\n" for s in SERIES), encoding="utf-8")
    (folder / "datasets.json").write_text(json.dumps({"both": {"csv": "list.csv", "description": "two series"}}), encoding="utf-8")
    if cuts is not None:
        (folder / "cuts").mkdir(exist_ok=True)
        (folder / "cuts" / "limits.py").write_text(cuts, encoding="utf-8")
        (folder / "cuts" / "__init__.py").write_text("from .limits import big\n", encoding="utf-8")
    return folder


def test_load_reads_the_manifest_the_datasets_and_the_cuts(tmp_path):
    folder = make_repo(tmp_path / "a", '[rq]\ndetector = 1\n[groups]\n"P*" = ["PA", "PB"]\n')
    a = analysis.load(folder)
    assert a.name == "toy" and a.rq.detector == 1 and a.groups == {"P*": ("PA", "PB")} and a.rq.files is None
    assert list(a.datasets()) == ["both"] and a.dataset("both") == folder.resolve() / "list.csv"
    assert a.cuts.big({"x": np.array([0.5, 2.0])}).tolist() == [False, True]
    with pytest.raises(KeyError, match="both"):
        a.dataset("nothing")


def test_load_by_environment_and_its_errors(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="say which analysis"):
        analysis.load()
    one, two = make_repo(tmp_path / "one"), make_repo(tmp_path / "two")
    monkeypatch.setenv("GOLDPAN_ANALYSIS", str(one))
    assert analysis.load().folder == one.resolve()
    with pytest.raises(ValueError, match="two analyses"):
        analysis.load(two)
    monkeypatch.delenv("GOLDPAN_ANALYSIS")
    with pytest.raises(ValueError, match="no analysis.toml"):
        analysis.load(tmp_path)


@pytest.mark.parametrize("manifest, message", [
    ('colour = "red"\n', "unknown key"),
    ('[rq]\nfiles = "/data/x.root"\n', "series"),
    ('[rq]\ndetector = "seven"\n', "whole number"),
    ('[rq]\nall_files = "yes"\n', "true or false"),
    ('[cuts]\nmodule = "../elsewhere"\n', "module"),
    ('requires_goldpan = "0.4"\n', "requires_goldpan"),
    ('series_pattern = "("\n', "regular expression"),
])
def test_a_manifest_that_is_not_valid_is_refused(tmp_path, manifest, message):
    with pytest.raises(ValueError, match=message):
        analysis.load(make_repo(tmp_path / "a", manifest))


def test_a_newer_goldpan_requirement_warns(tmp_path):
    with pytest.warns(UserWarning, match="needs goldpan"):
        analysis.load(make_repo(tmp_path / "a", 'requires_goldpan = ">=999"\n'))


def test_two_analyses_keep_their_own_cuts_and_none_is_an_error(tmp_path):
    one = analysis.load(make_repo(tmp_path / "one"))
    two = analysis.load(make_repo(tmp_path / "two", cuts="LIMIT = 3.0\ndef big(data):\n    return data['x'] > LIMIT\n"))
    data = {"x": np.array([2.0])}
    assert one.cuts.big(data).tolist() == [True] and two.cuts.big(data).tolist() == [False]
    with pytest.raises(ValueError, match="no cuts"):
        analysis.load(make_repo(tmp_path / "none", cuts=None)).cuts


def test_make_and_remove_a_dataset(tmp_path):
    folder = make_repo(tmp_path / "a")
    a = analysis.load(folder)
    (folder / "one.csv").write_text(f"series\n{SERIES[0]}\n", encoding="utf-8")
    entry = a.make_dataset("one", "one.csv", "just one")
    assert entry.csv == folder.resolve() / "one.csv" and list(a.datasets()) == ["both", "one"]
    assert json.loads((folder / "datasets.json").read_text(encoding="utf-8"))["one"]["csv"] == "one.csv"
    with pytest.raises(ValueError, match="already exists"):
        a.make_dataset("one", "one.csv")
    with pytest.raises(ValueError, match="is a series name"):
        a.make_dataset(SERIES[0], "one.csv")
    outside = tmp_path / "outside.csv"
    outside.write_text(f"series\n{SERIES[0]}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside"):
        a.make_dataset("far", outside)
    a.remove_dataset("one")
    assert list(a.datasets()) == ["both"] and (folder / "one.csv").is_file()


def test_a_declared_series_pattern_is_enforced(tmp_path):
    from goldpan import rqdata
    folder = make_repo(tmp_path / "a", "series_pattern = '\\d{8}_\\d{4,6}'\n")
    a = analysis.load(folder)
    (folder / "odd.csv").write_text("series\nrun-7\n", encoding="utf-8")
    with pytest.raises(ValueError, match="series_pattern"):
        a.make_dataset("odd", "odd.csv")
    with pytest.raises(ValueError, match="dataset names|looks like|series name"):
        a.make_dataset("24260101_000000", "list.csv")
    with pytest.raises(ValueError, match="neither a series name"):
        rqdata.load("botth", ["x"], analysis=a, files="/nowhere/{series}.root", detector=1)
    free = analysis.load(make_repo(tmp_path / "b"))                       # no pattern: any simple name is a series
    (free.folder / "odd.csv").write_text("series\nrun-7\n", encoding="utf-8")
    assert free.make_dataset("odd", "odd.csv").name == "odd"
    with pytest.raises(ValueError, match="no dataset 'botth'.*no file for a series 'botth'"):
        rqdata.load("botth", ["x"], analysis=free, files="/nowhere/{series}.root", detector=1)


@pytest.mark.parametrize("setting, call, events", [(None, None, 3), (True, None, 6), (True, False, 3), (None, True, 6)])
def test_all_files_of_the_analysis_reads_every_dump_and_the_call_wins(tmp_path, monkeypatch, setting, call, events):
    uproot = pytest.importorskip("uproot")
    from goldpan import rqdata
    monkeypatch.setenv(rqdata.ENV_CACHE, str(tmp_path / "cache"))
    pattern = (tmp_path / "rq").as_posix() + "/{series}_F*.root"
    line = "" if setting is None else f"all_files = {str(setting).lower()}\n"
    folder = make_repo(tmp_path / "a", f'[rq]\nfiles = "{pattern}"\ndetector = 1\n{line}')
    (tmp_path / "rq").mkdir()
    for dump in (1, 2):
        with uproot.recreate(tmp_path / "rq" / f"{SERIES[0]}_F000{dump}.root") as f:
            f["rq/events"] = {"dump": np.full(3, dump, dtype=np.int32), "event": np.arange(3, dtype=np.int32)}
            f["rq/det1"] = {"PAmax": np.zeros(3)}
    data = rqdata.load(SERIES[0], ["PAmax"], analysis=analysis.load(folder), all_files=call, verbose=False)
    assert len(data["event"]) == events


def test_the_registry_of_an_analysis(tmp_path, monkeypatch):
    folder = make_repo(tmp_path / "a")
    (folder / "registry").mkdir()
    (folder / "registry" / "readouts.toml").write_text(READOUT, encoding="utf-8")
    assert analysis.load(folder).registry.readout_config("TOY").pretrigger_samples == 100
    monkeypatch.setenv("GOLDPAN_ANALYSIS", str(folder))
    assert registry.load().readout_config("TOY").glitch_samples == 2
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setenv("GOLDPAN_REGISTRY", str(other))
    with pytest.raises(ValueError, match="two registries"):
        registry.load()


def test_rqdata_load_takes_a_dataset_name_and_the_settings_of_the_analysis(tmp_path, monkeypatch):
    uproot = pytest.importorskip("uproot")
    from goldpan import rqdata
    monkeypatch.setenv(rqdata.ENV_CACHE, str(tmp_path / "cache"))
    pattern = (tmp_path / "rq").as_posix() + "/{series}.root"
    folder = make_repo(tmp_path / "a", f'[rq]\nfiles = "{pattern}"\ndetector = 1\n[groups]\n"P*" = ["PA"]\n')
    (tmp_path / "rq").mkdir()
    for i, series in enumerate(SERIES):
        with uproot.recreate(tmp_path / "rq" / f"{series}.root") as f:
            f["rq/events"] = {"dump": np.ones(3, dtype=np.int32), "event": np.arange(3, dtype=np.int32)}
            f["rq/det1"] = {"PAmax": np.full(3, float(i))}
    data = rqdata.load("both", ["P*max"], analysis=analysis.load(folder), verbose=False)
    assert data.dataset == "both" and data["PAmax"].tolist() == [0.0] * 3 + [1.0] * 3


def test_layout_cuts_and_old_key_of_the_manifest(tmp_path):
    folder = make_repo(tmp_path / "a", '[rq]\ndetector = 1\n[rq.layout]\ndirectory = "rqDir"\ndetector_tree = "zip{n}"\n')
    assert analysis.load(folder).rq.layout.tree(7) == "zip7" and analysis.load(folder).rq.layout.event == "event"
    for i, (extra, words) in enumerate([('[rq.layout]\ntree = "x"\n', "unknown key"), ('[rq.layout]\ndetector_tree = "zip"\n', "needs"),
                                        ('[rq]\nphonon_channels = ["PA"]\n', "is now a group"), ('[groups]\nP = ["PA"]\n', "ending in"),
                                        ('[groups]\n"P*" = "PA"\n', "list of channel names")]):
        with pytest.raises(ValueError, match=words):
            analysis.load(make_repo(tmp_path / f"bad{i}", extra))


def test_marked_cuts_are_listed_with_what_they_need(tmp_path):
    folder = make_repo(tmp_path / "a", cuts=None)
    (folder / "cuts.py").write_text(
        "from goldpan.analysis import cut\n\n"
        "def helper(data):\n    return data\n\n"
        "@cut(needs=['b', 'a'])\ndef second(data):\n    \"\"\"Keeps the second.\n\n    More.\"\"\"\n\n"
        "@cut(needs=['a'])\ndef first(data):\n    pass\n", encoding="utf-8")
    a = analysis.load(folder)
    assert [(c.name, c.summary, c.needs) for c in a.list_cuts()] == [("first", "", ("a",)), ("second", "Keeps the second.", ("b", "a"))]
    assert "Keeps the second.  [needs: b, a]" in repr(a.list_cuts())
    assert a.needs("second") == ["b", "a"] and a.needs() == ["a", "b"]
    with pytest.raises(KeyError, match="helper"):
        a.needs("helper")
    with pytest.raises(TypeError):
        analysis.cut(needs="a")
