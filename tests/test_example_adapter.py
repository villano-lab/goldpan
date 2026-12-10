"""The example adapter of the guide "Writing an adapter" passes the conformance test, and behaves as the guide says."""
import numpy as np
import pytest

import example_adapter as npz
from goldpan import adapters
from goldpan.config import PulseConfig
from goldpan.testing import check_adapter

CONFIG = PulseConfig(pretrigger_samples=20, glitch_samples=2, sample_period_s=1e-6)
KW = dict(detector_name="TOY", config=CONFIG, series="S1", dump="F0001")


@pytest.fixture()
def sample(tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "toy.npz"
    np.savez(path, event=np.arange(10) + 100, period_s=1e-6, A=rng.normal(size=(10, 64)), B=rng.normal(size=(10, 64)))
    return path


def test_the_example_passes_the_conformance_test(sample):
    assert check_adapter(npz, sample, **KW) == ["read() returns Events", "the invariants of Events hold",
                                                "iter_chunks joined equals read", "a round trip loses nothing"]


def test_read_builds_the_events_the_guide_describes(sample):
    ev = npz.read(sample, **KW)
    assert ev.detector.channel_names() == ["A", "B"] and ev.n_events == 10 and ev.trace("A").shape == (10, 64)
    assert ev.quantities["event"].tolist() == list(range(100, 110)) and ev.quantities["series"].tolist()[0] == "S1"
    assert not ev.trace("A").flags.writeable
    assert npz.read(sample, channels=["B"], **KW).detector.channel_names() == ["B"]


def test_the_readout_is_checked_against_the_file(sample):
    with pytest.raises(ValueError, match="1 us.*0.8 us"):
        npz.read(sample, **{**KW, "config": PulseConfig(20, 2, 0.8e-6)})
    with pytest.raises(KeyError, match="no arrays"):
        npz.read(sample, channels=["Z"], **KW)


def test_it_registers_like_any_other_adapter(sample):
    adapters.register("toy-npz", npz)
    assert len(adapters.read(sample, format="toy-npz", **KW)) == 10


@pytest.mark.parametrize("with_events", [True, False])
def test_iter_chunks_reads_in_pieces_and_gives_the_events_of_read(tmp_path, monkeypatch, with_events):
    path = tmp_path / "toy.npz"
    extra = {"event": np.arange(10) + 100} if with_events else {}
    np.savez_compressed(path, period_s=1e-6, A=np.arange(640, dtype=np.uint16).reshape(10, 64), B=np.ones((10, 64)), **extra)
    whole = npz.read(path, **KW)
    sizes = []
    monkeypatch.setattr(npz.np, "frombuffer", lambda data, *a, f=np.frombuffer, **k: sizes.append(len(data)) or f(data, *a, **k))
    chunks = list(npz.iter_chunks(path, chunk=4, **KW))
    assert [len(c) for c in chunks] == [4, 4, 2]
    assert np.concatenate([c.quantities["event"] for c in chunks]).tolist() == whole.quantities["event"].tolist()
    for name in "AB":
        assert np.array_equal(np.concatenate([c.trace(name) for c in chunks]), whole.trace(name))
        assert chunks[0].trace(name).dtype == whole.trace(name).dtype
    assert max(sizes) == 4 * 64 * 8                        # never more than one piece of one array at once
