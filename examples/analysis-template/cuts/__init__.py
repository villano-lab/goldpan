"""The cuts of this analysis. Each takes `data`, a mapping of RQ name to array (what `goldpan.rqdata.load` returns), and gives one
boolean per event, True for an event to keep::

    from goldpan import analysis, rqdata

    toy = analysis.load("<this folder>")
    data = rqdata.load("example_list", toy.needs("random_triggers", "quiet"), analysis=toy)
    keep = toy.cuts.random_triggers(data) & toy.cuts.quiet(data)
"""
from .randoms import quiet, random_triggers
