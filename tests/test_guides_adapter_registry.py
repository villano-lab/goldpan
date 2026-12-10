"""The guides *Writing an adapter* and *Writing a registry*: their code works."""
import re
import tomllib
from pathlib import Path

import numpy as np
import pytest

from goldpan import dataset, registry
from goldpan.adapters import rq
from goldpan.data import RQData
from goldpan.testing import make_events

ROOT = Path(__file__).resolve().parent.parent


def blocks(guide: str, language: str) -> list:
    text = (ROOT / "docs" / "guides" / guide).read_text(encoding="utf-8")
    return re.findall(rf"^```{language}\n(.*?)^```", text, re.M | re.S)


def test_make_events_can_be_joined_to_a_table():
    events = make_events(event=[3, 5], channels=("A", "B"), n_samples=8)
    assert events.n_events == 2 and events.trace("B").shape == (2, 8)
    table = RQData({"series": events.quantities["series"], "dump": events.quantities["dump"],
                    "event": events.quantities["event"][::-1], "A_max": [50.0, 30.0]})
    assert rq.attach(events, table).quantities["A_max"].tolist() == [30.0, 50.0]


def test_the_read_in_the_adapter_guide_is_the_example():
    example = (ROOT / "tests" / "example_adapter.py").read_text(encoding="utf-8")
    block = next(b for b in blocks("writing-an-adapter.md", "python") if "NOT_CHANNELS = " in b)
    assert block[block.index("def read("):] in example
    pieces = next(b for b in blocks("writing-an-adapter.md", "python") if "def _blocks(" in b)
    assert pieces in example


def test_the_registry_of_the_guide_loads(tmp_path):
    (tmp_path / "detectors.toml").write_text(blocks("writing-a-registry.md", "toml")[0], encoding="utf-8")
    reg = registry.load(tmp_path, use_environment=False)
    record = reg.detector("MYDET")
    assert record.read_defaults("midas_scdms")["detector_id"] == 1 == record.read_defaults("midas")["detector_id"]
    assert reg.readout_config(record.readout).pretrigger_samples == 100
    registry.add_record(tmp_path, "detectors", "OTHERDET", {"number": 2, "readout": "MY_READOUT", "status": "inferred", "evidence": "test"})
    assert tomllib.loads((tmp_path / "detectors.toml").read_text(encoding="utf-8"))["detectors"]["OTHERDET"]["number"] == 2


def test_the_definition_of_the_registry_guide_loads(tmp_path):
    registry_block, definition = blocks("writing-a-registry.md", "toml")
    (tmp_path / "my-registry").mkdir()
    (tmp_path / "my-registry" / "detectors.toml").write_text(registry_block, encoding="utf-8")
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "my.dataset.toml").write_text(definition, encoding="utf-8")
    source = dataset.load(tmp_path / "work" / "my.dataset.toml").source()
    assert source.read["channels"] == {"A": [0, 0], "B": [0, 1]} and source.readout.glitch_samples == 10


def test_lists_given_as_columns_become_arrays():
    table = RQData({"series": ["s", "s"], "dump": ["F0001", "F0001"], "event": [1, 2]})
    table["A_max"] = [5.0, 7.0]
    table.update(starts=[[1.0], [2.0, 3.0]])
    assert all(isinstance(table[k], np.ndarray) for k in ("series", "dump", "event", "A_max"))
    assert table.take([1])["A_max"].tolist() == [7.0] and table.take([1])["starts"].tolist() == [[2.0, 3.0]]
    quantities = make_events(event=[1, 2]).quantities
    with pytest.raises(TypeError, match="read-only"):
        quantities |= {"A_max": [1.0, 2.0]}


def test_midas_scdms_is_the_midas_adapter(tmp_path):
    from goldpan import adapters
    from goldpan.adapters import midas, midas_scdms
    assert midas_scdms is midas and "midas_scdms" in adapters.available() and adapters.revision("midas_scdms") == midas.REVISION
    table = {"status": "inferred", "evidence": "test", "midas": {"detector_id": 1}}
    registry.add_record(tmp_path, "detectors", "OLD", table)
    assert registry.load(tmp_path, use_environment=False).detector("OLD").read_defaults("midas_scdms") == {"detector_id": 1}
    with pytest.raises(ValueError, match="same format"):
        registry.record_text("detectors", "BOTH", {**table, "midas_scdms": {"detector_id": 2}})
