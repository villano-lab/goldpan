"""Write invented RQ files for the example analysis, one per series, so that the guides can be followed without any real data.

    python make_example_data.py              # writes into ~/toy-rq, where analysis.toml looks
    python make_example_data.py <folder>     # writes somewhere else (then set GOLDPAN_RQ_FILES to "<folder>/{series}.root")

Needs uproot (`pip install "goldpan[root]"`). Delete this file once your analysis reads real data.
"""
import sys
from pathlib import Path

import numpy as np
import uproot

SERIES = ("99261201_010000", "99261201_020000", "99261202_010000")      # invented
CHANNELS = ("PA", "PB", "PC")
N_EVENTS = 1000


def write(folder):
    folder = Path(folder).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    for k, series in enumerate(SERIES):
        rng = np.random.default_rng(k)
        event_type = np.where(rng.random(N_EVENTS) < 0.5, 1, 2)
        pulse = (event_type == 1) | (rng.random(N_EVENTS) < 0.1)       # physics triggers, and pile-up in some randoms
        zip_tree = {}
        for ch in CHANNELS:
            std = rng.normal(2e-8, 1e-9, N_EVENTS)
            log_ratio = np.where(pulse, rng.uniform(1.0, 2.0, N_EVENTS), rng.normal(0.55, 0.04, N_EVENTS))
            zip_tree[f"{ch}std"] = std                                     # amps
            zip_tree[f"{ch}max"] = 10 ** log_ratio * std / 1e-6            # microamps
        with uproot.recreate(folder / f"{series}.root") as f:
            f["rqDir/eventTree"] = {"DumpNumber": np.ones(N_EVENTS, dtype=np.int64),
                                    "EventNumber": np.arange(N_EVENTS, dtype=np.int64), "EventType": event_type}
            f["rqDir/zip1"] = zip_tree
    return folder


if __name__ == "__main__":
    print(f"wrote {len(SERIES)} files into {write(sys.argv[1] if len(sys.argv) > 1 else '~/toy-rq')}")
