"""The repository loads as a goldpan analysis, its lists are sound and its cuts do what they say, on made-up events.

    python -m pytest tests -q
"""
from pathlib import Path

import numpy as np
import pytest

from goldpan import analysis, rqdata

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.filterwarnings("ignore:.*needs goldpan")


@pytest.fixture(scope="module")
def toy():
    return analysis.load(ROOT)


def events(log_ratios, channels):
    """Events whose log10(max/std) is `log_ratios` in every channel. `<channel>max` is in microamps, `<channel>std` in amps."""
    ratio = 10 ** np.asarray(log_ratios, dtype=float)
    std = np.full(len(ratio), 2e-8)
    data = {}
    for ch in channels:
        data[f"{ch}max"], data[f"{ch}std"] = ratio * std / 1e-6, std.copy()
    return data


def test_every_dataset_lists_series_once(toy):
    assert toy.datasets()
    for name, entry in toy.datasets().items():
        series = rqdata.series_list(entry.csv)
        assert series and len(series) == len(set(series)), name


def test_quiet_keeps_noise_and_removes_dead_channels_and_pulses(toy):
    data = events([0.55, 0.10, 1.50], toy.rq.phonon_channels)      # noise, too small, a pulse
    assert toy.cuts.quiet(data).tolist() == [True, False, False]


def test_one_channel_with_a_pulse_is_enough(toy):
    data = events([0.55, 0.55], toy.rq.phonon_channels)
    data[f"{toy.rq.phonon_channels[-1]}max"][1] *= 10
    assert toy.cuts.quiet(data).tolist() == [True, False]


def test_random_triggers(toy):
    assert toy.cuts.random_triggers({"EventType": np.array([1, 2])}).tolist() == [False, True]
