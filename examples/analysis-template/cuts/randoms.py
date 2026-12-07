"""Quiet random triggers. The general logic is in `goldpan.rq_cuts`; the numbers belong to this analysis and live here."""
import numpy as np
from goldpan import rq_cuts

from .settings import CHANNELS

QUIET_RQS = ["EventType", "P*max", "P*std"]          # what these cuts need from the RQ files

# Where the numbers come from (write this for every number):
#   INVENTED for the example data. In a real analysis, name the notebook, the dataset and the date, for instance
#   "log10(max/std) histogram of random triggers in dataset example_list, notebook 02, 2026-12-03".
LOW = 0.35                                           # below this a channel is not behaving
PILEUP = {"PA": 0.75, "PB": 0.75, "PC": 0.75}        # above this a channel has a pulse in it


def random_triggers(data):
    """True for random triggers (`EventType` 2 in the example data)."""
    return np.asarray(data["EventType"]) == 2


def quiet(data):
    """True where every channel is between `LOW` and its `PILEUP` threshold. It does not look at `EventType`."""
    ratios = rq_cuts.phonon_log_ratios(data, CHANNELS)
    return rq_cuts.loose_randoms(ratios, LOW, PILEUP)
