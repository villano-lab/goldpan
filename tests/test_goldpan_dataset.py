"""goldpan.dataset: the dataset definition file, and reading pulses with their processed quantities."""
import tomllib
import warnings
from pathlib import Path

import awkward as ak
import numpy as np
import pytest

from goldpan import dataset
from goldpan.adapters import parquet
from goldpan.config import DCRC_RUN76, PulseConfig, Z7
from goldpan.data import ChannelInfo, Detector, Events, Readout
from goldpan.dataset import Dataset, Source, Step

N_SAMPLES = 1100


def toy_events(n=4, series="S1", dump="F0001", seed=0):
    det = Detector("TOY", (ChannelInfo("A", role="phonon"), ChannelInfo("B", role="phonon"), ChannelInfo("Q", role="charge")),
                   Readout.single(N_SAMPLES, DCRC_RUN76))
    rng = np.random.default_rng(seed)
    return Events.from_arrays(det, {c: rng.normal(100, 3, size=(n, N_SAMPLES)) for c in "ABQ"}, series=series, dump=dump)


def spec_text(raw, extra_source="", steps=None, top='name = "toy"\noutput = "out"'):
    steps = steps if steps is not None else ('[[processing]]\nalgorithm = "peak"\nchannels = "role:phonon"\n'
                                              '[processing.params]\nglitch_samples = "@readout.glitch_samples"\n'
                                              'amps_per_adc = 2.5\n')
    return (f"[dataset]\n{top}\n\n[[sources]]\nname = \"raw\"\nformat = \"parquet\"\npaths = [{str(raw)!r}]\n"
            f"detector = \"TOY\"\n{extra_source}\n{steps}")


@pytest.fixture(autouse=True)
def no_output_root(monkeypatch):
    monkeypatch.delenv(dataset.ENV_OUTPUT, raising=False)          # a developer's own GOLDSLUICE_OUTPUT must not change these tests


@pytest.fixture
def raw(tmp_path):
    parquet.write(toy_events(), tmp_path / "raw")
    return tmp_path / "raw" / "TOY" / "S1_F0001.parquet"


def write(tmp_path, text, name="toy.dataset.toml"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_load_reads_sources_steps_and_a_relative_output(tmp_path, raw):
    spec = dataset.load(write(tmp_path, spec_text(raw)))
    assert spec.name == "toy" and spec.output == tmp_path.resolve() / "out"
    assert [s.name for s in spec.sources] == ["raw"] and spec.sources[0].detector == "TOY"
    assert spec.steps == (Step("peak", "role:phonon", {"glitch_samples": "@readout.glitch_samples", "amps_per_adc": 2.5}),)
    assert spec.source() is spec.sources[0] and spec.source("raw") is spec.sources[0]
    with pytest.raises(KeyError, match="no source 'x'"):
        spec.source("x")


def test_read_attaches_the_processed_quantities_to_events_that_already_have_the_trigger_type(tmp_path):
    """goldsluice writes what the adapter knows about each event (trigger_type) into the output, so the raw events and the table both have it."""
    labels = np.array(["Physics", "Unknown", "Physics", "Unknown"])
    parquet.write(toy_events().with_quantities(trigger_type=labels), tmp_path / "raw")
    raw_file = tmp_path / "raw" / "TOY" / "S1_F0001.parquet"
    ds = Dataset.open(write(tmp_path, spec_text(raw_file)))
    processed = toy_events().with_quantities(trigger_type=labels, A=ak.zip({"adc_max": np.arange(4.0)}))
    parquet.write(processed, ds.spec.output)
    ev = ds.read()
    assert ev.quantities["trigger_type"].to_list() == labels.tolist() and ev.quantities["A"]["adc_max"].to_list() == [0.0, 1.0, 2.0, 3.0]


def test_a_relative_output_goes_under_goldsluice_output_when_it_is_set_and_a_full_path_never_does(tmp_path, raw, monkeypatch):
    root = tmp_path / "root"
    monkeypatch.setenv(dataset.ENV_OUTPUT, str(root))
    assert dataset.load(write(tmp_path, spec_text(raw))).output == root / "out"                       # relative: under the root
    full = tmp_path / "elsewhere"
    top = f'name = "toy"' + chr(10) + f'output = {str(full)!r}'
    assert dataset.load(write(tmp_path, spec_text(raw, top=top), "b.toml")).output == full             # full path: as written
    monkeypatch.setenv(dataset.ENV_OUTPUT, "   ")
    assert dataset.load(write(tmp_path, spec_text(raw))).output == tmp_path.resolve() / "out"          # blank = not set
    monkeypatch.delenv(dataset.ENV_OUTPUT)
    assert dataset.load(write(tmp_path, spec_text(raw))).output == tmp_path.resolve() / "out"          # not set: next to the file


def test_the_output_root_is_not_part_of_the_fingerprint(tmp_path, raw, monkeypatch):
    a = dataset.load(write(tmp_path, spec_text(raw)))
    monkeypatch.setenv(dataset.ENV_OUTPUT, str(tmp_path / "root"))
    b = dataset.load(write(tmp_path, spec_text(raw)))
    assert a.output != b.output and dataset.fingerprint(a, a.sources[0]) == dataset.fingerprint(b, b.sources[0])


SERIES_CSV = "series,hv_v,trigger\nS1,-34.0,DCRC1pA 2\nS2,0.0,DCRC1pA 100\n"
METADATA_TOP = 'name = "toy"\noutput = "out"\nmetadata = "series.csv"'


def test_the_metadata_key_references_a_csv_next_to_the_definition_and_the_file_is_read_when_it_is_used(tmp_path, raw):
    spec = dataset.load(write(tmp_path, spec_text(raw, top=METADATA_TOP)))                     # the file need not exist to load the definition
    assert spec.metadata == tmp_path.resolve() / "series.csv"
    with pytest.raises(ValueError, match="metadata"):
        spec.run_metadata()
    (tmp_path / "series.csv").write_text(SERIES_CSV, encoding="utf-8")
    table = spec.run_metadata()
    assert list(table["series"]) == ["S1", "S2"] and list(table["hv_v"]) == [-34.0, 0.0] and list(table["trigger"]) == ["DCRC1pA 2", "DCRC1pA 100"]
    plain = dataset.load(write(tmp_path, spec_text(raw), "b.toml"))
    assert plain.metadata is None and plain.run_metadata() is None
    for bad in ('metadata = 3', 'metadata = ""'):
        with pytest.raises(ValueError, match="metadata must be"):
            dataset.load(write(tmp_path, spec_text(raw, top='name = "t"\noutput = "o"\n' + bad), "c.toml"))


def test_the_metadata_does_not_change_the_fingerprint(tmp_path, raw):
    a = dataset.load(write(tmp_path, spec_text(raw)))
    b = dataset.load(write(tmp_path, spec_text(raw, top=METADATA_TOP), "b.toml"))
    assert dataset.fingerprint(a, a.sources[0]) == dataset.fingerprint(b, b.sources[0])


def test_processed_joins_the_series_values_to_the_events_when_it_reads_them(tmp_path, raw):
    (tmp_path / "series.csv").write_text(SERIES_CSV.replace("S2", "S1_other"), encoding="utf-8")
    ds_path = write(tmp_path, spec_text(raw, top=METADATA_TOP))
    ds = Dataset.open(ds_path)
    parquet.write(Events.concatenate(toy_events(3, series="S1"), toy_events(2, series="S1_other", dump="F0002")), ds.spec.output)
    q = ds.processed().quantities
    assert q["hv_v"].to_list() == [-34.0] * 3 + [0.0] * 2 and q["trigger"].to_list() == ["DCRC1pA 2"] * 3 + ["DCRC1pA 100"] * 2
    assert "hv_v" not in ds.processed(metadata=False).quantities.fields                     # asked not to
    (tmp_path / "series.csv").write_text(SERIES_CSV.replace("S2", "S1_other").replace("-34.0", "-36.0"), encoding="utf-8")
    assert Dataset.open(ds_path).processed().quantities["hv_v"].to_list()[0] == -36.0       # a new value needs no reprocessing


def test_processed_names_a_series_the_table_does_not_list_and_refuses_a_column_that_is_a_quantity(tmp_path, raw):
    (tmp_path / "series.csv").write_text("series,hv_v\nS1,-34.0\n", encoding="utf-8")
    ds = Dataset.open(write(tmp_path, spec_text(raw, top=METADATA_TOP)))
    parquet.write(Events.concatenate(toy_events(2, series="S1"), toy_events(2, series="S9", dump="F0002")), ds.spec.output)
    with pytest.raises(KeyError, match="S9"):
        ds.processed()
    parquet.write(toy_events(2, series="S1").with_quantities(hv_v=np.zeros(2)), tmp_path / "clash")
    clash = write(tmp_path, spec_text(raw, top='name = "toy"\noutput = "clash"\nmetadata = "series.csv"'), "clash.toml")
    with pytest.raises(ValueError, match="hv_v"):
        Dataset.open(clash).processed()


def _two_steps(raw, second):
    first = '[[processing]]\nalgorithm = "lowpass"\nname = "lp"\nchannels = "role:phonon"\n[processing.params]\ncutoff_hz = 5e4\n\n'
    return spec_text(raw, steps=first + second)


def test_a_step_may_have_a_name_an_input_and_a_suffix_and_they_are_checked_when_loaded(tmp_path, raw):
    second = '[[processing]]\nalgorithm = "peak"\nchannels = "role:phonon"\ninput = "lp"\nsuffix = "_lp"\n'
    steps = dataset.load(write(tmp_path, _two_steps(raw, second))).steps
    assert (steps[0].name, steps[0].input, steps[0].suffix) == ("lp", None, "")
    assert (steps[1].name, steps[1].input, steps[1].suffix) == (None, "lp", "_lp")
    for bad, message in [('input = "nosuch"', "not the name of an earlier step"),
                         ('input = "later"', "not the name of an earlier step"),
                         ('suffix = "a b"', "suffix must be"),
                         ('name = "1x"', "name must be"),
                         ('name = "lp"', "two steps are named")]:
        text = _two_steps(raw, '[[processing]]\nalgorithm = "peak"\nchannels = "role:phonon"\n' + bad + "\n")
        with pytest.raises(ValueError, match=message):
            dataset.load(write(tmp_path, text, "bad.toml"))


def test_an_input_must_be_a_step_above_it(tmp_path, raw):
    text = spec_text(raw, steps='[[processing]]\nalgorithm = "peak"\nchannels = "all"\ninput = "lp"\n\n'
                                '[[processing]]\nalgorithm = "lowpass"\nname = "lp"\nchannels = "all"\n')
    with pytest.raises(ValueError, match="earlier step"):
        dataset.load(write(tmp_path, text))


def test_the_name_input_and_suffix_enter_the_fingerprint_only_when_written(tmp_path, raw):
    plain = dataset.load(write(tmp_path, spec_text(raw)))
    assert dataset.step_record(plain.steps[0]) == {"algorithm": "peak", "channels": "role:phonon", "params": dict(plain.steps[0].params)}
    named = dataset.load(write(tmp_path, spec_text(raw).replace('algorithm = "peak"', 'algorithm = "peak"\nname = "p"\nsuffix = "_p"'), "n.toml"))
    assert dataset.step_record(named.steps[0])["name"] == "p" and dataset.step_record(named.steps[0])["suffix"] == "_p"
    assert dataset.fingerprint(plain, plain.sources[0]) != dataset.fingerprint(named, named.sources[0])


def test_the_readout_is_a_preset_or_all_three_numbers_never_a_default(tmp_path, raw):
    assert dataset.load(write(tmp_path, spec_text(raw, 'readout = "Z7"'))).sources[0].readout == Z7
    inline = 'readout = { pretrigger_samples = 10, glitch_samples = 1, sample_period_s = 1e-6 }'
    assert dataset.load(write(tmp_path, spec_text(raw, inline))).sources[0].readout == PulseConfig(10, 1, 1e-6)
    with pytest.raises(ValueError, match=r"needs \['glitch_samples', 'sample_period_s'\]"):
        dataset.load(write(tmp_path, spec_text(raw, 'readout = { pretrigger_samples = 10 }')))
    with pytest.raises(ValueError, match="not a preset"):
        dataset.load(write(tmp_path, spec_text(raw, 'readout = "NOSUCH"')))


@pytest.mark.parametrize("edit, message", [
    ('format = "parquet"\n', "needs 'format'"),
    ('detector = "TOY"\n', "needs 'detector'"),
    ('[dataset]\nname = "toy"\noutput = "out"\n', "needs a \\[dataset\\] table"),
    ('output = "out"', "needs 'output'"),
    ('algorithm = "peak"\n', "needs 'algorithm'"),
    ('channels = "role:phonon"\n', "needs 'channels'"),
])
def test_missing_pieces_are_named(tmp_path, raw, edit, message):
    text = spec_text(raw)
    with pytest.raises(ValueError, match=message):
        dataset.load(write(tmp_path, text.replace(edit, "", 1)))


def test_channels_must_be_all_a_role_or_a_list(tmp_path, raw):
    bad = spec_text(raw).replace('channels = "role:phonon"', 'channels = "phonons"')
    with pytest.raises(ValueError, match="channels must be"):
        dataset.load(write(tmp_path, bad))


def test_unknown_keys_are_refused_so_a_typo_is_not_silent(tmp_path, raw):
    with pytest.raises(ValueError, match=r"unknown key\(s\) \['readuot'\]"):
        dataset.load(write(tmp_path, spec_text(raw, 'readuot = "Z7"')))
    with pytest.raises(ValueError, match=r"unknown key\(s\) \['procesing'\]"):
        dataset.load(write(tmp_path, spec_text(raw) + "\n[[procesing]]\nalgorithm = 'x'\n"))


def test_bad_toml_and_a_newer_format_version(tmp_path, raw):
    with pytest.raises(ValueError, match="not valid TOML"):
        dataset.load(write(tmp_path, "[dataset\n"))
    with pytest.raises(ValueError, match="newer than this goldpan"):
        dataset.load(write(tmp_path, spec_text(raw, top='name = "t"\noutput = "o"\nformat_version = 99')))


def test_source_files_expand_globs_in_order_and_refuse_patterns_that_match_nothing(tmp_path):
    for n in ("b", "a"):
        (tmp_path / f"{n}.dump").write_text("x")
    src = Source("s", "idx", ("*.dump",), "D", None, {}, tmp_path)
    assert [f.name for f in src.files()] == ["a.dump", "b.dump"]
    with pytest.raises(ValueError, match="matches nothing"):
        Source("s", "idx", ("*.none",), "D", None, {}, tmp_path).files()
    with pytest.raises(ValueError, match="matches nothing"):
        Source("s", "idx", ("absent.dump",), "D", None, {}, tmp_path).files()


def test_step_channels_by_role_name_or_all(tmp_path):
    det = toy_events().detector
    assert Step("peak", "all", {}).channel_names(det) == ["A", "B", "Q"]
    assert Step("peak", "role:phonon", {}).channel_names(det) == ["A", "B"]
    assert Step("peak", ("B",), {}).channel_names(det) == ["B"]
    with pytest.raises(ValueError, match="no channel with role 'nope'"):
        Step("peak", "role:nope", {}).channel_names(det)
    with pytest.raises(KeyError):
        Step("peak", ("Z",), {}).channel_names(det)


def test_readout_references_resolve_from_the_data_and_unknown_ones_are_refused():
    step = Step("peak", "all", {"g": "@readout.glitch_samples", "p": "@readout.pretrigger_samples", "n": 5, "s": "text"})
    assert step.resolve(DCRC_RUN76) == {"g": 10, "p": 500, "n": 5, "s": "text"}
    with pytest.raises(ValueError, match="the readout has"):
        Step("peak", "all", {"g": "@readout.gain"}).resolve(DCRC_RUN76)
    with pytest.raises(ValueError, match="does not give sample_period_s"):
        Step("peak", "all", {"t": "@readout.sample_period_s"}).resolve(PulseConfig(10, 1, None))


def test_the_fingerprint_changes_with_the_processing_and_the_reading_but_not_with_the_name(tmp_path, raw):
    base = dataset.load(write(tmp_path, spec_text(raw)))
    same = dataset.load(write(tmp_path, spec_text(raw, top='name = "renamed"\noutput = "elsewhere"'), "b.toml"))
    other = dataset.load(write(tmp_path, spec_text(raw).replace("2.5", "3.5"), "c.toml"))
    read = dataset.load(write(tmp_path, spec_text(raw, "[sources.read]\nchannels = ['A']"), "d.toml"))
    fp = lambda s: dataset.fingerprint(s, s.sources[0])
    assert fp(base) == fp(same) != fp(other)
    assert fp(read) != fp(base)


def test_read_raw_reads_one_file_whole_or_in_chunks(tmp_path, raw):
    src = dataset.load(write(tmp_path, spec_text(raw))).sources[0]
    whole = list(dataset.read_raw(src, raw))
    assert len(whole) == 1 and whole[0].n_events == 4
    pieces = list(dataset.read_raw(src, raw, chunk=3))
    assert [p.n_events for p in pieces] == [3, 1]


def test_an_adapter_that_needs_a_readout_says_so_and_unknown_read_arguments_are_refused(tmp_path):
    from goldpan.adapters import midas
    src = Source("m", "midas", ("x.mid",), "D", None, {"channels": {"A": 0}}, tmp_path)
    with pytest.raises(ValueError, match="needs a readout"):
        list(dataset.read_raw(src, tmp_path / "x.mid"))
    src = Source("m", "midas", ("x.mid",), "D", DCRC_RUN76, {"colour": 1}, tmp_path)
    with pytest.raises(ValueError, match=r"has no argument \['colour'\]"):
        list(dataset.read_raw(src, tmp_path / "x.mid"))
    assert midas.read                                                              # the adapter exists; only its arguments were wrong


def processed_events(n=4):
    """What goldsluice writes: the key and one record per channel, no pulses."""
    ev = toy_events(n)
    q = ak.Array({"series": ev.quantities["series"], "dump": ev.quantities["dump"], "event": ev.quantities["event"],
                  "A": ak.zip({"adc_max": ev.trace("A").max(axis=1)}, depth_limit=1)})
    return Events(ev.detector, {}, q, {})


def test_read_attaches_the_processed_quantities_to_the_pulses_and_processed_alone_has_no_pulses(tmp_path, raw):
    spec = write(tmp_path, spec_text(raw))
    ds = Dataset.open(spec)
    with pytest.raises(FileNotFoundError, match="python -m goldsluice run"):
        ds.processed()
    parquet.write(processed_events(), tmp_path / "out")
    q = ds.processed()
    assert not q.traces and q.n_events == 4
    ev = ds.read()
    assert sorted(ev.traces) == [("A", "main"), ("B", "main"), ("Q", "main")]
    np.testing.assert_array_equal(ak.to_numpy(ev.quantities["A"]["adc_max"]), ev.trace("A").max(axis=1))
    assert "A" not in ak.fields(ds.read(processed=False).quantities)
    assert "Dataset(" in repr(ds)


def test_read_names_the_file_the_batch_run_has_not_covered(tmp_path, raw):
    spec = write(tmp_path, spec_text(raw))
    parquet.write(processed_events(2), tmp_path / "out")                         # only 2 of the 4 events were processed
    with pytest.raises(ValueError, match="has the batch run covered this file"):
        Dataset.open(spec).read()


def test_the_output_is_parquet_unless_the_file_says_root_and_names_the_detector(tmp_path, raw):
    plain = dataset.load(write(tmp_path, spec_text(raw)))
    assert (plain.output_format, plain.root_detector) == ("parquet", None)
    root = dataset.load(write(tmp_path, spec_text(raw, top='name = "t"\noutput = "o"\noutput_format = "root"\nroot_detector = 7'), "r.toml"))
    assert (root.output_format, root.root_detector) == ("root", 7)
    for top, message in [('output_format = "root"', "needs root_detector"),
                         ('output_format = "root"\nroot_detector = "7"', "needs root_detector"),
                         ('output_format = "root"\nroot_detector = true', "needs root_detector"),
                         ('output_format = "root"\nroot_detector = -1', "needs root_detector"),
                         ('root_detector = 7', "only applies"),
                         ('output_format = "hdf5"', "must be one of")]:
        with pytest.raises(ValueError, match=message):
            dataset.load(write(tmp_path, spec_text(raw, top='name = "t"\noutput = "o"\n' + top), "x.toml"))


def test_the_root_output_changes_the_fingerprint_but_a_parquet_definition_keeps_the_one_it_had(tmp_path, raw):
    fp = lambda s: dataset.fingerprint(s, s.sources[0])
    top = 'name = "t"\noutput = "o"\n'
    plain = dataset.load(write(tmp_path, spec_text(raw)))
    explicit = dataset.load(write(tmp_path, spec_text(raw, top=top + 'output_format = "parquet"'), "e.toml"))
    root7 = dataset.load(write(tmp_path, spec_text(raw, top=top + 'output_format = "root"\nroot_detector = 7'), "r7.toml"))
    root8 = dataset.load(write(tmp_path, spec_text(raw, top=top + 'output_format = "root"\nroot_detector = 8'), "r8.toml"))
    assert fp(plain) == fp(explicit) != fp(root7) != fp(root8)


def test_processed_says_where_root_output_is_read_instead_of_failing_obscurely(tmp_path, raw):
    spec = write(tmp_path, spec_text(raw, top='name = "t"\noutput = "o"\noutput_format = "root"\nroot_detector = 7'))
    with pytest.raises(ValueError, match="rq_root.read"):
        Dataset.open(spec).processed()


# ---- writing a definition: dump and dumps

def test_dump_writes_a_file_that_loads_as_the_same_definition(tmp_path, raw):
    definition = {
        "dataset": {"name": "toy", "output": "out", "description": 'a "quoted" C:\\path, unicode: é, 日本', "format_version": dataset.FORMAT_VERSION,
                    "metadata": "series.csv"},
        "sources": [{"name": "raw", "format": "parquet", "paths": [str(raw), "~/idx/a b"], "glob": "~/idx/S*_F[0-9][0-9][0-9][0-9]",
                     "detector": "TOY", "readout": {"pretrigger_samples": 500, "glitch_samples": 10, "sample_period_s": 0.8e-6},
                     "read": {"channels": {"A": [0, 0], "B": [0, 1]}, "roles": {"A": "phonon", "B": "phonon"}, "flag": True}}],
        "processing": [{"algorithm": "lowpass", "channels": ["A", "B"], "name": "lp",
                        "params": {"cutoff_hz": 50e3, "order": 4, "sample_period_s": "@readout.sample_period_s"}},
                       {"algorithm": "peak", "channels": "role:phonon", "input": "lp", "suffix": "_lp",
                        "params": {"glitch_samples": "@readout.glitch_samples", "amps_per_adc": 1.5e-9}}],
    }
    path = tmp_path / "sub" / "toy.dataset.toml"
    spec = dataset.dump(definition, path, header="Written by a test.\nSecond line.")
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Written by a test.\n# Second line.\n\n[dataset]\n") and "[sources.read]" in text and "[processing.params]" in text
    assert tomllib.loads(text) == definition                                    # the same definition, in the same order of tables
    assert spec.raw == definition and spec.path == path.resolve() and [s.name for s in spec.steps] == ["lp", None]
    assert spec.steps[1].input == "lp" and spec.steps[1].suffix == "_lp" and spec.metadata == path.parent.resolve() / "series.csv"
    assert dataset.dumps(spec) == text.split("\n\n", 1)[1]                      # a spec gives the same text (without the header)


def test_dump_checks_the_definition_first_and_writes_nothing_when_it_fails(tmp_path, raw):
    good = tomllib.loads(spec_text(raw))
    target = write(tmp_path, "keep me", "toy.dataset.toml")
    for bad, match in (({**good, "extra": {}}, "unknown key"),
                       ({**good, "dataset": {**good["dataset"], "oops": 1}}, "oops"),
                       ({**good, "processing": [{"algorithm": "peak", "channels": "role:phonon", "input": "nobody"}]}, "not the name of an earlier step"),
                       ({**good, "sources": []}, "at least one"),
                       ({**good, "dataset": {**good["dataset"], "metadata": ""}}, "metadata must be")):
        with pytest.raises(ValueError, match=match):
            dataset.dump(bad, target)
    assert target.read_text(encoding="utf-8") == "keep me"


def test_dumps_refuses_what_toml_has_no_value_for(tmp_path, raw):
    good = tomllib.loads(spec_text(raw))
    for value in (None, Path("a"), {1: 2}, object()):
        bad = {**good, "processing": [{"algorithm": "peak", "channels": "role:phonon", "params": {"x": value}}]}
        with pytest.raises(ValueError):
            dataset.dumps(bad, base=tmp_path)


def test_floats_and_special_strings_survive_the_round_trip(tmp_path, raw):
    good = tomllib.loads(spec_text(raw))
    params = {"a": 1e-9, "b": -2.5e20, "c": float("inf"), "d": float("-inf"), "e": 3.0, "f": "tab\there \\ \"q\" \x7f", "g": [1, 2.5, "x"], "h": {"n key": 1, "k": {"z": [1]}}}
    out = tomllib.loads(dataset.dumps({**good, "processing": [{"algorithm": "peak", "channels": "all", "params": params}]}, base=tmp_path))
    assert out["processing"][0]["params"] == params
    nan = tomllib.loads(dataset.dumps({**good, "processing": [{"algorithm": "peak", "channels": "all", "params": {"n": float("nan")}}]}, base=tmp_path))
    assert nan["processing"][0]["params"]["n"] != nan["processing"][0]["params"]["n"]


# ---- the detector of a stream, and the status file of an output folder -----------------------------------------------------------

def test_stream_matches_says_whether_a_dataset_has_this_detector(tmp_path):
    ev = toy_events()
    assert parquet.stream_matches(tmp_path / "none", ev.detector) is None                  # no dataset yet: nothing to disagree with
    parquet.write(ev, tmp_path / "ds")
    assert parquet.stream_matches(tmp_path / "ds", ev.detector) is True
    other = Detector("TOY", ev.detector.channels, Readout.single(N_SAMPLES, PulseConfig(450, 10, 0.8e-6)))         # another pretrigger window
    assert parquet.stream_matches(tmp_path / "ds", other) is False
    assert parquet.stream_matches(tmp_path / "ds", Detector("OTHER", ev.detector.channels, ev.detector.readout)) is None   # no such stream
    with pytest.raises(ValueError, match="different detector"):
        parquet.write(Events.from_arrays(other, {c: np.zeros((1, N_SAMPLES)) for c in "ABQ"}, series="S1", dump="F0009"), tmp_path / "ds")


def test_output_status_is_read_from_the_status_file_and_an_unfinished_run_is_warned_about(tmp_path):
    parquet.write(toy_events(), tmp_path / "rawds")
    spec = tmp_path / "toy.dataset.toml"
    spec.write_text(spec_text(tmp_path / "rawds" / "TOY" / "S1_F0001.parquet"), encoding="utf-8")
    out = tmp_path / "out"
    parquet.write(toy_events(), out)
    ds = Dataset.open(spec)
    assert dataset.output_status(out) is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ds._processed()                                                                     # no status file: no warning
    (out / dataset.STATUS_FILE).write_text('{"state": "running", "started": "2026-11-02T12:00:00"}', encoding="utf-8")
    assert dataset.output_status(out)["state"] == "running"
    with pytest.warns(UserWarning, match="did not finish"):
        ds._processed()
    (out / dataset.STATUS_FILE).write_text('{"state": "complete"}', encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ds._processed()



# ---- root_layout and [groups] (format 9)

ROOT_TOP = 'name = "t"\noutput = "o"\noutput_format = "root"\nroot_detector = 7\n'


def test_root_layout_names_the_trees_and_keys_and_only_goes_with_root_output(tmp_path, raw):
    layout = 'root_layout = { directory = "rqDir", event_tree = "eventTree", detector_tree = "zip{n}" }'
    spec = dataset.load(write(tmp_path, spec_text(raw, top=ROOT_TOP + layout)))
    assert (spec.root_layout.directory, spec.root_layout.detector_tree, spec.root_layout.dump) == ("rqDir", "zip{n}", "dump")
    assert dataset.load(write(tmp_path, spec_text(raw, top=ROOT_TOP), "n.toml")).root_layout is None
    for top, message in [('name = "t"\noutput = "o"\n' + layout, "only applies"),
                         (ROOT_TOP + 'root_layout = { detector_tree = "zip" }', "needs {n}"),
                         (ROOT_TOP + 'root_layout = { tree = "zip{n}" }', "unknown key"),
                         (ROOT_TOP + 'root_layout = "zip{n}"', "root_layout")]:
        with pytest.raises(ValueError, match=message):
            dataset.load(write(tmp_path, spec_text(raw, top=top), "x.toml"))


def test_root_layout_changes_the_fingerprint_and_is_named_by_processed(tmp_path, raw):
    fp = lambda s: dataset.fingerprint(s, s.sources[0])
    plain = dataset.load(write(tmp_path, spec_text(raw, top=ROOT_TOP)))
    named = dataset.load(write(tmp_path, spec_text(raw, top=ROOT_TOP + 'root_layout = { detector_tree = "zip{n}" }'), "l.toml"))
    assert fp(plain) != fp(named)
    with pytest.raises(ValueError, match="layout="):
        Dataset(named).processed()


GROUP_STEPS = ('[groups]\n"P*" = ["A", "B"]\n\n[[processing]]\nalgorithm = "peak"\nchannels = "P*"\n'
               '[processing.params]\nglitch_samples = 10\namps_per_adc = 2.5\n')


def test_a_step_may_use_a_group_of_the_definition(tmp_path, raw):
    spec = dataset.load(write(tmp_path, spec_text(raw, steps=GROUP_STEPS)))
    assert spec.groups == {"P*": ("A", "B")}
    assert spec.steps[0].channels == "P*"
    detector = toy_events().detector
    assert spec.steps[0].channel_names(detector, spec.groups) == ["A", "B"]
    with pytest.raises(ValueError, match="not a group"):
        spec.steps[0].channel_names(detector)
    plain = dataset.load(write(tmp_path, spec_text(raw), "p.toml"))
    other = dataset.load(write(tmp_path, spec_text(raw, steps=GROUP_STEPS.replace('["A", "B"]', '["A"]')), "o.toml"))
    assert dataset.fingerprint(spec, spec.sources[0]) != dataset.fingerprint(other, other.sources[0])
    assert plain.groups == {}


def test_groups_must_be_written_and_well_formed(tmp_path, raw):
    undeclared = GROUP_STEPS.replace('[groups]\n"P*" = ["A", "B"]\n\n', '')
    for steps, message in [(undeclared, "not a group"),
                           (GROUP_STEPS.replace('"P*" = ', '"P" = ').replace('channels = "P*"', 'channels = "all"'), "ending in"),
                           (GROUP_STEPS.replace('["A", "B"]', '"A"'), "list of channel names")]:
        with pytest.raises(ValueError, match=message):
            dataset.load(write(tmp_path, spec_text(raw, steps=steps), "g.toml"))


def test_dump_writes_groups_and_a_root_layout_back(tmp_path, raw):
    text = spec_text(raw, top=ROOT_TOP + 'root_layout = { detector_tree = "zip{n}" }', steps=GROUP_STEPS)
    spec = dataset.load(write(tmp_path, text))
    again = dataset.dump(spec, tmp_path / "again.dataset.toml")
    assert again.groups == spec.groups and again.root_layout == spec.root_layout
