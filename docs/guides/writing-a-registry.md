# Writing a registry

A **registry** is a folder of text files that records the facts about your detectors: how they are read out, and which channel is wired where. goldpan holds none of these facts itself, so that the same library works for any experiment.

**Do you need one?** Not to read a file: every adapter takes the detector name, the channels and the readout as arguments. A registry saves you from typing them again, and lets a dataset definition name a detector instead of spelling it out. There is one registry per analysis.

## 1. Make the folder

Make a folder, for example `my-registry`, and put one or more files ending in `.toml` in it. goldpan reads them all. Here is a complete file, `detectors.toml`, with invented values:

```toml
format_version = 1

[readouts.MY_READOUT]
pretrigger_samples = 100        # samples before the pulse, used as the baseline
glitch_samples = 10             # leading samples to skip
sample_period_s = 1e-6          # seconds per sample
status = "inferred"
evidence = "estimated from the average of 100 traces"

[detectors."MYDET"]
number = 1
readout = "MY_READOUT"
status = "confirmed"
evidence = "wiring table of the experiment, page 3"

[detectors."MYDET".idx]         # arguments of idx.read
channels = { A = [0, 0], B = [0, 1] }

[detectors."MYDET".midas]       # arguments of midas.read (SuperCDMS MIDAS files)
detector_id = 1
channels = { A = 0, B = 1 }
```

- **A readout** needs all three numbers. There are no defaults.
- **A detector** names its readout. `number` is the detector number in the data files, if they have one.
- **A table named after a file format** (`.idx`, `.midas` for SuperCDMS MIDAS files, or the name of your own adapter) holds the arguments of that adapter's `read` for this detector.
- **Every record needs `status` and `evidence`.** `status` is `"confirmed"` when a file or a document says so, and `"inferred"` when it is your estimate. `evidence` says where the value comes from, so that the next person can judge it.

Other keys of a detector are `type_code`, `tower`, `plane`, `odb_name`, `description` and `series`; of a readout, `description` and `series`. An unknown key is an error, and so is a name defined twice. {py:mod}`goldpan.registry` specifies the format.

## 2. Check it

Loading the folder checks it:

```python
from goldpan import registry

reg = registry.load("my-registry")
print(reg.detector("MYDET").read_defaults("idx"))
print(reg.readout_config("MY_READOUT"))
```

A mistake raises an error that names the file and the record.

## 3. Use it

To read a file yourself:

```python
from goldpan import registry
from goldpan.adapters import idx

reg = registry.load("my-registry")
record = reg.detector("MYDET")
events = idx.read("dumps/myseries_F0001", detector_name="MYDET", config=reg.readout_config(record.readout),
                  **record.read_defaults("idx"))
```

In a dataset definition, name the folder once and then the detector; the readout and the arguments of `read` come from the registry:

```toml
[dataset]
name = "my-data"
output = "my-output"
registry = "../my-registry"     # relative to the definition file

[[sources]]
format = "idx"
detector = "MYDET"
glob = "dumps/*"
```

Instead of naming the folder each time, you can set the environment variable `GOLDPAN_REGISTRY` to it; `registry.load()` then needs no argument.

## Adding records from Python

`add_record` checks a record in the same way and appends it to a file of the folder:

```python
from goldpan import registry

registry.add_record("my-registry", "detectors", "OTHERDET",
                    {"number": 2, "readout": "MY_READOUT", "status": "inferred", "evidence": "same wiring as MYDET, not checked"})
```

For SuperCDMS MIDAS files, `goldpan.adapters.midas.detectors(path)` lists what a file says about each detector, and `registry_entry` writes the start of a record from it.

Keep the folder under version control, in a repository of its own or inside your analysis repository (see {doc}`starting-an-analysis`).
