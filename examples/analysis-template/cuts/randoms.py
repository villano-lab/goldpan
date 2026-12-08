"""Quiet random triggers. The general logic is in `goldpan.rq_cuts`; the numbers belong to this analysis and live here."""
import numpy as np
from goldpan import rq_cuts
from goldpan.analysis import cut

from .settings import CHANNELS

# Where the numbers come from (write this for every number):
#   INVENTED for the example data. In a real analysis, name the notebook, the dataset and the date, for instance
#   "log10(max/std) histogram of random triggers in dataset example_list, notebook 02, 2026-12-03".
LOW = 0.35                                           # below this a channel is not behaving
PILEUP = {"CA": 0.75, "CB": 0.75, "CC": 0.75}        # above this a channel has a pulse in it


@cut(needs=["trigger_type"])
def random_triggers(data):
    """True for random triggers (`trigger_type` 2 in the example data)."""
    return np.asarray(data["trigger_type"]) == 2


@cut(needs=["C*max", "C*std"])
def quiet(data):
    """True where every channel is between `LOW` and its `PILEUP` threshold."""
    ratios = rq_cuts.log_ratios(data, CHANNELS)
    return rq_cuts.loose_randoms(ratios, LOW, PILEUP)
