# How gold* fits together

**gold\*** (said "gold star") is the name for the packages of this family: [goldpan](https://github.com/villano-lab/goldpan), [goldsluice](https://github.com/villano-lab/goldsluice) and [goldmap](https://github.com/villano-lab/goldmap), with the registries (such as `goldreg-R76`) that hold the facts about detectors.

![Block diagram of gold*: raw data files are read by goldpan adapters into Events, reduced by goldsluice into RQ files, loaded by goldpan as one RQData table and analysed; the user supplies adapters, a registry, a dataset definition, run metadata and an analysis repository](gold-star.svg)

- **Dependencies:** `goldsluice` needs `goldpan`, and `goldmap` needs both. `goldpan` needs neither.
- **Pulses with their RQs:** `Dataset.read()` gives `Events` with the RQs attached; `goldpan.adapters.rq.attach` joins any `RQData` to `Events`.
- **A registry** is optional when you read files yourself: every adapter takes the detector, channels and readout as arguments.
- **Your own adapter** works in your own Python; `goldsluice run` cannot load it yet ([goldsluice issue 14](https://github.com/villano-lab/goldsluice/issues/14)).
- **Algorithms** are built into `goldsluice`: a new one is added there.

The diagram describes the `develop` branches, which can be ahead of the released packages.

**This is the reference for how gold\* works as a whole.** A change to how the packages work together updates it, in all three repositories: this is the master copy; `goldsluice` and `goldmap` hold identical copies.
