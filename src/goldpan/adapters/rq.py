"""RQs from any source, and how they join an `Events`.

The RQ adapters (`goldpan.adapters.rq_root`, `goldpan.adapters.parquet.read_rq`, and any you add) return an `RQData`: flat columns, one
row per event, the key columns (`series`, `dump`, `event`) first. `attach` adds such a table to an `Events` of the same
events, matching on the key (an awkward table with the same fields works too), so the RQs of the reconstruction can be compared with, or cut on together with, what the library
computes from the traces::

    ev = rq.attach(ev, rq_root.read(path, detector=7, branches=["PTOFamps", "P*std"]))
    ev.quantities["PTOFamps"]
"""
from typing import Sequence

import awkward as ak

from ..data import KEY_COLUMNS, Events, RQData, _key_column
from ..status import DONE, status


@status(DONE)
def attach(events: Events, table, *, on: Sequence[str] = KEY_COLUMNS, prefix: str = "") -> Events:
    """`events` with the columns of `table` (an `RQData`, or an awkward table with one record per event) added, each event matched to the
    row of `table` with the same `on` fields.

    Every event must have exactly one row in `table` (extra rows are ignored); otherwise `ValueError` names the first events
    without. The fields of `table` that are in the key (`series`, `dump`, `event`) are not copied, and a field with the name of
    an existing quantity is refused unless `prefix` is given (it is put before the names of the new columns). `on` lets you
    match on fewer fields, for example `("dump", "event")` when the two sources name the series differently."""
    if isinstance(table, RQData):
        keys, fields = table, [f for f in table if f not in KEY_COLUMNS]
    else:                                                          # an awkward table (nested fields stay nested)
        for k in on:
            if k not in ak.fields(table):
                raise ValueError(f"the table has no field {k!r} to match on; it has {ak.fields(table)[:6]}...")
        keys = RQData({k: _key_column(table, k) for k in on})
        fields = [f for f in ak.fields(table) if f not in KEY_COLUMNS]
    rows = keys.rows_of(events, on)
    new = fields
    clash = [prefix + f for f in new if prefix + f in ak.fields(events.quantities)]
    if clash:
        raise ValueError(f"the events already have {clash}; pass prefix= to keep both")
    return events.with_quantities(**{prefix + f: table[f][rows] for f in new})
