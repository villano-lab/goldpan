"""The name of the SuperCDMS MIDAS adapter that says what it reads: `goldpan.adapters.midas_scdms` is the module
`goldpan.adapters.midas` (the older name, which keeps working) under another name. Documented there."""
import sys

from . import midas

sys.modules[__name__] = midas          # the same module, not a copy: one REVISION, one set of functions
