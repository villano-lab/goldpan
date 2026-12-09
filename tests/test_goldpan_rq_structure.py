"""RQData is the one structure for RQs: its link to pulses by key, the Parquet reader, and `rqdata.load` for Parquet and for a
dataset definition."""
import warnings
from pathlib import Path

import awkward as ak
import numpy as np
import pytest

from goldpan import analysis, dataset, rqdata
from goldpan.adapters import parquet, rq
from goldpan.config import DCRC_RUN76
from goldpan.data import ChannelInfo, Detector, Events, Readout, RQData

N = 50


def pulses(series="S1", dump="F0001", n=6, offset=0):
    det = Detector("TOY", (ChannelInfo("A", role="phonon"), ChannelInfo("B", role="phonon")), Readout.single(N, DCRC_RUN76))
    rng = np.random.default_rng(offset)
    return Events.from_arrays(det, {c: rng.normal(10, 1, size=(n, N)) for c in "AB"}, series=series, dump=dump,
                              event=np.arange(offset, offset + n))


def with_quantities(ev):
    q = {k: ev.quantities[k] for k in ak.fields(ev.quantities)}
    q["A"] = ak.zip({"adc_max": ev.trace("A").max(axis=1), "std": ev.trace("A").std(axis=1)}, depth_limit=1)
    q["B"] = ak.zip({"adc_max": ev.trace("B").max(axis=1)}, depth_limit=1)
    return Events(ev.detector, {}, ak.Array(q), {})


def rqs(series="S1", dump="F0001", event=(0, 1, 2), **columns):
    n = len(event)
    return RQData({"series": np.full(n, series), "dump": np.full(n, dump), "event": np.asarray(event),
                   **{k: np.asarray(v, dtype=float) for k, v in columns.items()}})


# ---- the link by key

def test_rows_of_matches_events_on_the_key_whatever_the_order():
    table = rqs(event=(2, 0, 1), CAmax=[20, 0, 10])
    ev = pulses(n=3)
    assert table.rows_of(ev).tolist() == [1, 2, 0]
    assert table.select(ev)["CAmax"].tolist() == [0, 10, 20]
    assert table.take(table["CAmax"] > 5).n_events == 2


def test_rows_of_refuses_missing_events_and_double_rows():
    with pytest.raises(ValueError, match="no row in the table"):
        rqs(event=(0, 1)).rows_of(pulses(n=3))
    with pytest.raises(ValueError, match="two rows"):
        rqs(event=(0, 0, 1)).rows_of(pulses(n=2))
    with pytest.raises(ValueError, match="no field 'nope'"):
        rqs().rows_of(pulses(n=3), on=("nope",))


def test_the_key_is_series_dump_and_event_together():
    a, b = rqs(series="S1", event=(0, 1)), rqs(series="S2", event=(0, 1))
    both = RQData.concatenate(a, b)
    assert both.rows_of(pulses("S2", n=2)).tolist() == [2, 3]
    assert both.rows_of(pulses("S1", n=2)).tolist() == [0, 1]


def test_attach_takes_an_rqdata_and_the_events_get_flat_columns():
    ev = pulses(n=3)
    out = rq.attach(ev, rqs(event=(2, 0, 1), CAmax=[20, 0, 10]))
    assert ak.to_list(out.quantities["CAmax"]) == [0.0, 10.0, 20.0]
    assert "CAmax" not in ev.quantities.fields


def test_concatenate_fills_a_missing_column_with_nan_and_with_metadata_adds_by_series(tmp_path):
    both = RQData.concatenate(rqs(CAmax=[1, 2, 3]), rqs(series="S2", CBmax=[4, 5, 6]))
    assert both.n_events == 6 and np.isnan(both["CAmax"][3:]).all() and np.isnan(both["CBmax"][:3]).all()
    csv = tmp_path / "meta.csv"
    csv.write_text("series,hv_v\nS1,-20\nS2,-73\n", encoding="utf-8")
    assert both.with_metadata(csv)["hv_v"].tolist() == [-20.0] * 3 + [-73.0] * 3
    with pytest.raises(ValueError, match="have the name of an RQ column"):
        both.with_metadata(csv).with_metadata(csv)


# ---- Parquet quantities as RQData

@pytest.fixture
def output(tmp_path):
    """A goldsluice-style output, one dataset folder per dump (so the tests can name one file): quantities only, nested per channel (format 1)."""
    for dump, n, off in (("F0001", 4, 0), ("F0002", 3, 10)):
        ev = with_quantities(pulses(dump=dump, n=n, offset=off))
        parquet.write(ev, tmp_path / dump)
    return tmp_path


def test_read_rq_gives_flat_names_and_reads_only_what_is_asked(output):
    t = parquet.read_rq(output / "F0001" / "TOY" / "S1_F0001.parquet", ["A_adc_max", "B_*", "nothing"])
    assert t.fields == ["series", "dump", "event", "A_adc_max", "B_adc_max", "nothing"]
    assert t.n_events == 4 and np.isnan(t["nothing"]).all()
    assert not any(k.startswith("traces") for k in t)
    everything = parquet.read_rq(output / "F0001" / "TOY" / "S1_F0001.parquet")
    assert set(everything) == {"series", "dump", "event", "A_adc_max", "A_std", "B_adc_max"}
    np.testing.assert_allclose(everything["A_adc_max"], ak.to_numpy(parquet.read(output / "F0001").quantities["A"]["adc_max"]))


def test_read_rq_of_a_dataset_folder_and_a_list_of_files_concatenates(output):
    one = parquet.read_rq(output / "F0002", ["A_adc_max"])
    assert one.n_events == 3 and one["dump"].tolist() == ["F0002"] * 3 and one["event"].tolist() == [10, 11, 12]


# ---- rqdata.load for Parquet, and for a dataset definition

def test_load_reads_parquet_by_the_ending_of_files_with_the_cache(output, tmp_path, monkeypatch):
    monkeypatch.setenv("GOLDPAN_CACHE", str(tmp_path / "cache"))
    pattern = str(output / "F*" / "TOY" / "{series}_*.parquet")
    d = rqdata.load("S1", ["A_adc_max", "B_adc_max"], files=pattern, all_files=True, verbose=False)
    assert isinstance(d, RQData) and d.n_events == 7 and d["dump"].tolist() == ["F0001"] * 4 + ["F0002"] * 3
    again = rqdata.load("S1", ["A_adc_max"], files=pattern, all_files=True, verbose=False)
    np.testing.assert_array_equal(again["A_adc_max"], d["A_adc_max"])
    assert list((tmp_path / "cache").rglob("*.npz")), "the read was cached"


def test_load_needs_no_detector_number_for_parquet_and_says_for_root(output, monkeypatch):
    monkeypatch.delenv("GOLDPAN_RQ_DETECTOR", raising=False)
    pattern = str(output / "F*" / "TOY" / "{series}_*.parquet")
    rqdata.load("S1", ["A_adc_max"], files=pattern, all_files=True, cache=False, verbose=False)
    with pytest.raises(ValueError, match="detector"):
        rqdata.load("S1", ["A_adc_max"], files=pattern, all_files=True, format="root", cache=False, verbose=False)
    with pytest.raises(ValueError, match="format must be"):
        rqdata.load("S1", ["A_adc_max"], files=pattern, format="hdf5", cache=False, verbose=False)


def test_an_analysis_can_say_the_format_and_groups_work_on_parquet_names(tmp_path, output, monkeypatch):
    monkeypatch.setenv("GOLDPAN_CACHE", str(tmp_path / "cache"))
    folder = tmp_path / "an"
    folder.mkdir()
    (folder / "analysis.toml").write_text(
        'format_version = 1\nname = "t"\n[rq]\nfiles = ' + repr(str(output / "F*" / "TOY" / "{series}_*.parquet")) +
        '\nall_files = true\nformat = "parquet"\n[groups]\n"C*" = ["A", "B"]\n', encoding="utf-8")
    z = analysis.load(folder)
    assert z.rq.format == "parquet"
    d = rqdata.load("S1", ["C*_adc_max"], analysis=z, verbose=False)
    assert [k for k in d if k.endswith("adc_max")] == ["A_adc_max", "B_adc_max"]
    (folder / "analysis.toml").write_text('format_version = 1\nname = "t"\n[rq]\nformat = "hdf5"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="format must be"):
        analysis.load(folder)


def test_load_reads_the_output_of_a_dataset_definition_with_its_run_metadata(tmp_path):
    raw = tmp_path / "raw"
    parquet.write(pulses(n=4), raw)
    out = tmp_path / "out"
    parquet.write(with_quantities(pulses(n=4)), out)
    meta = tmp_path / "series.csv"
    meta.write_text("series,hv_v\nS1,-73\n", encoding="utf-8")
    spec = tmp_path / "t.dataset.toml"
    spec.write_text(f'[dataset]\nname = "t"\noutput = "out"\nmetadata = "series.csv"\n\n[[sources]]\nname = "raw"\nformat = "parquet"\n'
                    f'paths = [{str(raw / "TOY" / "S1_F0001.parquet")!r}]\ndetector = "TOY"\n'
                    '[[processing]]\nalgorithm = "peak"\nchannels = "all"\n[processing.params]\nglitch_samples = 1\namps_per_adc = 1.0\n',
                    encoding="utf-8")
    d = rqdata.load("S1", ["A_adc_max"], definition=spec, cache=False, verbose=False)
    assert d.n_events == 4 and d["hv_v"].tolist() == [-73.0] * 4
    assert "hv_v" not in rqdata.load("S1", ["A_adc_max"], definition=spec, metadata=False, cache=False, verbose=False)


def test_processed_still_works_but_is_deprecated(tmp_path):
    raw = tmp_path / "raw"
    parquet.write(pulses(n=4), raw)
    parquet.write(with_quantities(pulses(n=4)), tmp_path / "out")
    spec = tmp_path / "t.dataset.toml"
    spec.write_text(f'[dataset]\nname = "t"\noutput = "out"\n\n[[sources]]\nname = "raw"\nformat = "parquet"\n'
                    f'paths = [{str(raw / "TOY" / "S1_F0001.parquet")!r}]\ndetector = "TOY"\n'
                    '[[processing]]\nalgorithm = "peak"\nchannels = "all"\n[processing.params]\nglitch_samples = 1\namps_per_adc = 1.0\n',
                    encoding="utf-8")
    ds = dataset.Dataset.open(spec)
    with pytest.warns(DeprecationWarning, match="rqdata.load"):
        ds.processed()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ds.read().quantities["A"]["adc_max"] is not None              # read() itself does not warn


def test_an_unfinished_run_is_warned_about_by_load_of_a_definition(tmp_path):
    raw = tmp_path / "raw"
    parquet.write(pulses(n=4), raw)
    parquet.write(with_quantities(pulses(n=4)), tmp_path / "out")
    (tmp_path / "out" / dataset.STATUS_FILE).write_text('{"state": "running", "started": "today"}', encoding="utf-8")
    spec = tmp_path / "t.dataset.toml"
    spec.write_text(f'[dataset]\nname = "t"\noutput = "out"\n\n[[sources]]\nname = "raw"\nformat = "parquet"\n'
                    f'paths = [{str(raw / "TOY" / "S1_F0001.parquet")!r}]\ndetector = "TOY"\n'
                    '[[processing]]\nalgorithm = "peak"\nchannels = "all"\n[processing.params]\nglitch_samples = 1\namps_per_adc = 1.0\n',
                    encoding="utf-8")
    with pytest.warns(UserWarning, match="did not finish"):
        rqdata.load("S1", ["A_adc_max"], definition=spec, cache=False, verbose=False)


def test_read_rq_of_files_with_different_columns_fills_nan(tmp_path):
    first = with_quantities(pulses(dump="F0001", n=3))
    second = pulses(dump="F0002", n=2, offset=10)
    second = Events(second.detector, {}, ak.Array({**{k: second.quantities[k] for k in ak.fields(second.quantities)},
                                                 "A": ak.zip({"adc_max": second.trace("A").max(axis=1)}, depth_limit=1)}), {})
    parquet.write(first, tmp_path / "one")
    parquet.write(second, tmp_path / "two")
    files = [tmp_path / "one" / "TOY" / "S1_F0001.parquet", tmp_path / "two" / "TOY" / "S1_F0002.parquet"]
    t = RQData.concatenate(*[parquet.read_rq(f) for f in files])
    both = parquet.read_rq(files[0], ["A_adc_max", "A_std", "B_adc_max"])
    assert t.n_events == 5 and np.isnan(t["A_std"][3:]).all() and np.isnan(t["B_adc_max"][3:]).all()
    assert not np.isnan(both["A_std"]).any()
