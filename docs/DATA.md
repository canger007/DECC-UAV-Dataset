# Data dictionary

Paths are relative to the repository root. CSVs use a header row. Pandas opens `.csv.gz` directly. Agent, plan, run and iteration identifiers in solver files start at zero. The field table uses UAVs 1–4. The data sizes and column meanings below apply to this archive.

## Main computation · `data/main/`

| File | Contents |
|---|---|
| `demand.csv` | 42 rows in canonical order. `case_name` and 256 cell requirements per row. Every row sums to 2,400. |
| `runs.csv` | Three historical exports joined without averaging. Method, batch ID, case, run, stage and measurements. Local file-path columns and duplicate folder labels were removed. |
| `configs.csv` | Extracted solver settings for 71 method–map combinations with original logs. |
| `selections.csv.gz` | 10,650 iteration rows. Keys are `method,case_name,Run,Iteration`, followed by candidate IDs in `agent-0` through `agent-127`. |
| `orders.csv.gz` | The first data row gives the station of each UAV. Rows `order_0` through `order_159` store ordered visits as integer lists for each agent. |
| `Baseline.agent_zlib` | Per-agent candidate costs and 256-element integer sensing vectors. |
| `DECC-UAV.agent_zlib` | Per-agent costs and binary occupancy vectors, 256 cells × 96 slots, stored as packed bits. |
| `targets.u8.gz` | The original converted target arrays, in the same row order as `demand.csv`. One unsigned byte per entry, shape (42, 256, 96), C order. |

A case such as `random_2400_0.5_01` means random demand, 2,400 total units, nominal coverage 0.5 and map ID 01. Ratios 0.3, 0.4, 0.5, 0.6 and 0.7 have 7, 6, 10, 9 and 10 maps respectively. Each has 10 runs per method. The analysis uses the 42 cases common to the measured outputs. Other generated maps are excluded.

The key for one observation is `(method, case_name, source_run_id, stage)`. The method labels `Baseline` and `DECC-UAV` correspond to historical filename prefixes `UAV` and `CA`. `batch_run_id` identifies an export. `before_pf` and `after_pf` refer to the same selected plan set before and after APF adjustment. Use `source_run_id` to join to `Run`. Use the largest iteration within each run. Missing solver choices are left absent.

### Read candidate plans

```python
from decc.archive import agents, demands, targets, waypoints

agent, costs, matrix = next(agents("DECC-UAV"))
occupancy = matrix[0].reshape(256, 96)
print(agent, costs[0], occupancy.sum())
case = "random_2400_0.5_01"
index = demands().index.get_loc(case)
print(targets()[index].shape)
paths, station_ids = waypoints("DECC-UAV", case, run=0)
print(station_ids[0], paths[0])
```

`agents` streams 128 blocks. Each block starts with two little-endian 32-bit unsigned integers, the agent ID and compressed byte count. After zlib decompression, the header `<IIB` gives candidate count, vector dimension and mode. Each of 160 records contains a little-endian 64-bit floating point cost and a vector. Mode 1 stores 256 unsigned bytes. Mode 0 stores 3,072 bytes, unpacked with `bitorder="little"`. Cell-major indexing uses `96 * cell + slot`. `waypoints` returns grid coordinates and dwell amounts for offline replay. The grid mapping used there is `x = cell % 16` and `y = cell // 16`.

### Metrics

| Column or derived measure | Meaning |
|---|---|
| `num_drones` | Fleet size, 128 in the main experiment. |
| `number_of_collisions` | Potential events detected by the offline evaluator. The cross, parallel and destination-occupied columns record the evaluator's subtypes. |
| `total_flights_distance`, `total_collision_distance` | Flight distance and distance associated with potential collisions in replay grid units. |
| `risk_of_collision` | Archived distance ratio, rounded by the evaluator. Recomputing it from rounded distances can change the last digit. |
| `number_of_flights`, `average_collisions_per_flight` | Flight segments and mean potential events per segment. |
| `total_duration_of_flights`, `total_hover_duration` | Fleet totals in the evaluator's time units. |
| `sensing_mismatch_pct`, `undersensing_pct`, `oversensing_pct` | Historical mismatch and components. Some oversensing values exceed 100%. No clipping or silent correction is applied. |
| `task_completion_pct` | Historical sensing efficiency, computed as 100 minus `undersensing_pct`. See [sensing cross-check](REPRODUCIBILITY.md#sensing-cross-check). |
| `duration_per_uav` | Sum of flight and hover duration divided by fleet size. Used as the computational energy proxy. |

Fig. 4 first averages each measure by method and coverage. The plotting code applies `log(1+x) / log(1+max(x))` across all ten values for that measure. Sensing enters in percentage units and risk as a fraction. The score uses normalized sensing divided by the product of normalized risk and energy, each with `1e-6` added. The plot applies the same log scaling to this ratio. Improvements are relative to the baseline within each coverage. The sign is reversed for risk and energy so lower values count as improvements. The headline percentages average five coverage-specific relative changes with equal weight.

Fig. 5 matches by map and run before APF. Pairs must be within one percentage point of sensing efficiency. Risk is in percent. Energy is scaled by the largest single duration-per-UAV value among all 840 pre-APF rows. Bins use pair-mean efficiency and half-open intervals from 40% to 70% in five-point steps. Averaging first within each map gives each map equal weight. Each interval uses 20,000 paired map resamples with seed 20260922. Single-map bins have no estimated interval.

Fig. 7 averages by map, stage and method. Its scatterplots compare sensing with potential event counts or total hover duration. The ternary diagram uses the log of one plus event counts, hover duration and sensing. Each is clipped to the pooled 5th and 95th percentiles and rescaled. Lower event counts and hover times receive higher scores. The three scores are divided by their sum. These shares differ from Fig. 4's aggregate score.

## Smaller experiments

- **`data/replay/`** holds the 8×8 example target, route library, two selection logs and the reference demand snapshots. The figure uses DECC-UAV run 0 and baseline run 19. Its cumulative collision curve is an example-specific count, distinct from the main distance ratio.
- **`data/diagnostics/`** contains the Appendix C 8×8 experiments. `last_selections.csv.gz` has 40,000 final rows from 2,000 method, fleet size and map combinations. Only the first `agents` choice columns apply. `demand.csv` contains 250 targets. `plans.csv.gz` and `positions.csv.gz` hold 2,560 candidates and their cell histories. `by_map.csv.gz`, `events.csv.gz` and `grouped.csv` provide saved summaries. Each fleet size (8, 16, 24, 32) has 20 runs per method and map. Recorded final iterations are 39 for the baseline and 19 for DECC-UAV.
- **`data/communication/`** contains the allocation packets (`*_EPOS.bin.gz`), their per-message metadata, the codec and storage audits, per-method mission summaries, log-validation records and the paired table. Each allocation packet has a big-endian four-byte file length prefix excluded from transmitted payload totals. MB and kB are decimal. Large execution logs are regenerated locally.
- **`data/outdoor/`** includes the 4×4 target, route library and four choices per method. `overall.csv` and `per_uav.csv` are transcribed from Table 5 of the manuscript. `model_reference.csv` comes from the planning workbook and uses a normalized 30-minute time axis. Its curves are synthetic. Only the table values refer to the field observations. Battery use is expressed in percentage points.

`data/SHA256SUMS` covers the distributed input files. Its paths start from the repository root.
