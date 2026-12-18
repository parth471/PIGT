# Milestone 2 | Protocol frozen

[Protocol](SPATIAL_EXTREME_PROTOCOL.md) · [Regions](regional_support.csv) · [Support](event_support_summary.csv) · [Digests](extreme_threshold_inventory.json)

Frozen assignments confirm that the last F3 training history ends 12 July 2024 and predicts 13 July. F1 ends 11/12 November 2023 and F2 ends 11/12 March 2024 (input/target). Each node supplies 369, 490 and 613 observed training values per derived field. Thresholds use only usable training targets. No forecast performance was analyzed.

The seven regions cover 12,225 nodes in three complementary partitions and the full domain. Shallow water covers 476 nodes and 3.87% of approximate area. No shoreline inference is made.

## Primary support across 2024

|Mask|Node-days|Active dates|Area-time %|
|---|---:|---:|---:|
|High SST|429108|165|9.6248|
|Low salinity|417645|330|9.3589|
|High salinity|153204|358|3.4091|
|Strong current|317132|366|7.0790|
|High waves|295792|117|6.6026|
|Strong wind|348990|168|7.7901|
|Low pressure|471505|89|10.5523|
|Strong-wind direction|348990|168|7.7901|
|Calm direction|121|5|0.0027|
|Other direction|4125239|366|92.2072|
|Compound|139651|52|3.1157|

F1 has no primary low-pressure or compound support. F2 contributes 122,502 compound node-days on 39 dates in eight runs. F3 contributes 17,149 on 13 dates in four runs. The corresponding annual broad and strict totals are 286,909 and 79,774. Daily fields are spatially correlated and runs are not independent events. Calm direction is descriptive only. Out of 231 fold × region × event rows per setting, 64 primary, 46 broad and 78 strict rows fail at least one positive-support minimum. Passing that screen alone does not authorize inference. Retain the fixed cutoffs even when support is sparse. Relative tails do not establish named events.

## Verification and reproduction

From the repository root in the existing CPU environment:

~~~powershell
.venv\Scripts\python.exe -m src.models.phase6_protocol
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_phase[456]*.py"
~~~

The generator verifies the Milestone 1 inventory against the original files, regenerates seven machine-readable results and stores 24 NPY files (159,407,326 bytes) under locally ignored data/phase6. No prediction copies are created. Keep the directory-local wildcard exclusion if transferring these files. The two Markdown documents are narrative records. The generator compares 256- and 384-node threshold tiles and seven- and eleven-day mask chunks. Two full runs gave identical inventory hashes for all derived arrays. The 693 support records share observation masks across six models. Folds, target order and coordinate hashes remain locked to Phase 5.

CPU discovery ran 114 tests, 110 passed and four CUDA tests skipped. All 13 Phase 6 tests passed. A previously observed NumPy ndarray size warning recurred (expected 16, got 96). Milestone 1 independently checked depth, mask and coordinates across netCDF4 and h5netcdf. The warning remains unresolved. A PyTorch nested-tensor warning also appeared. No packages changed.

No bootstrap estimates, detection scores or model contrasts were computed. Milestone 3 remains pending.
