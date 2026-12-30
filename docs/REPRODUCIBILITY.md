# Reproduction guide and known limitations

This release keeps three operations separate. The first re-aggregates saved results. The second replays saved choices and message streams. The third generates new experiments. Results from the third operation depend on the implementation, environment and random seeds.

## Status by experiment

| Experiment | Verified locally | Remaining limits |
|---|---|---|
| Main plots | The CSV aggregation matches the original per-map spreadsheet values for event counts, hover time and historical sensing. Fig. 5 preserves all map/run pairings. | Historical sensing differs from route-based recomputation. |
| Candidate encoding | All 20,480 archived occupancy vectors and 42 target arrays regenerate exactly using the archived conversion conventions. | Some conventions differ from the manuscript setup. |
| I-EPOS | Both methods reproduced run 0 on `random_2400_0.5_01`, including the serialized message streams. | A compatible external JAR is needed for a fresh solver run. 13 DECC-UAV maps have no surviving selection log here. |
| M-SET | Pre-APF collision and duration statistics match for both methods on the paired example. | The historical mission exports and APF random states are unavailable. Fresh sensing and after-APF records may differ. |
| Eight-UAV trajectory | All eight remaining-demand snapshots match the saved arrays. | These are illustrative runs. |
| Appendix C | All 2,000 map summaries match recomputation from 40,000 final selections to numerical precision. | The classification rule is specific to this experiment. |
| Communication and storage | Both 20 Hz replays reproduced the archived uncompressed message hashes locally. Both had 128 verified landings. | One paired case under idealized communication. Compression can vary with zlib version. |
| Outdoor study | The route model matches the 312 stored model samples. Per-UAV distances and battery drops sum to Table 5 totals. | The public files do not allow independent reconstruction of GPS event counts or field sensing percentages. |

## Sensing cross-check

```bash
python -m decc.audit
```

Open `outputs/sensing_audit.csv`. It has one row per method, map and run before APF. The historical calculation uses `100 - undersensing_pct`. Three additional columns record different calculations from the candidate libraries.

- `direct_cell_pct` caps the aggregate dwell vector at each cell's demand.
- `waypoint_pct` reconstructs the ordered visits used by the M-SET path reader, including repeated visits.
- `occupancy_pct` sums recorded flight and hover occupancy per cell and caps it at three 20-second samples per original demand unit.

The first two round the unsatisfied percentage to two decimals before subtracting it from 100. `difference_pp` is the direct cell calculation minus the historical percentage. Empty estimates denote missing traces. All **710** available choices differ from the historical sensing percentages by more than 0.01 percentage point under each of the three checks. For example, on `random_2400_0.5_01` run 0, both historical values are 56.86%. The direct dwell calculation gives 99.54% for the baseline and 92.12% for DECC-UAV.

These comparisons do not establish which historical transformation produced the stored percentages. They affect the interpretation of sensing efficiency, the aggregate score, the matched-efficiency comparison and the deployment plots. Keep the original files unchanged when investigating the historical evaluation. The current analysis gives no basis for substituting one of these alternative percentages for the reported value.

## Configuration provenance

- The manuscript setup table lists 80 candidate plans per UAV, 40 iterations and four bases. The 71 available main solver configurations instead record 160 candidates and 15 iterations. The shared plan library has station indices 0–15. The separate eight-UAV example uses four corner bases.
- The occupancy exporter uses a 16×16 grid with a 200-unit cell pitch, a speed of 8.5 and a 20-second step. The generation map and the 20 Hz mission model use a 1,600 m square with 100 m cells. The exporter represents movement during its sampled window. A return leg is not appended by that encoder. The mission simulator explicitly adds a return leg.
- A 96-slot vector can contain unused trailing slots. The archived converter writes a prefix of ones for demands of at most 32 units. Its overflow branch writes 96 twos when three samples per unit exceed 96. This occurs in 246 cells across 15 maps. The candidate occupancy vectors remain binary. `python -m decc.check_encoding` verifies these details.
- Baseline traces cover all 42 maps. DECC-UAV traces cover 29. `data/main/configs.csv` lists the available combinations. The 130 remaining DECC-UAV runs still have saved before/after measurements. The release leaves those missing choices blank.

## Replaying a single case

```bash
python -m decc.replay --method Baseline
python -m decc.replay --method DECC-UAV --apf --seed 42
```

The default is `random_2400_0.5_01` run 0. Use `--case` and `--run` to change it. The script reconstructs ordered dwell points, writes a 16×16 mission CSV, runs the offline evaluator and optionally adjusts the routes with APF. Inspect `metrics.json` under `outputs/replay/`. Each nonzero difference is computed as the new value minus the historical value. The seed is for the new replay. It does not recover the server's original random state.

## Communication and storage

```bash
python -m pip install -r requirements-mission.txt
python -m decc.codec
python -m decc.check_storage
python -m decc.mission --method Baseline --bases 16 --priority
python -m decc.mission --method DECC-UAV --bases 16 --priority
python -m decc.validate_mission
```

This optional simulation is CPU-intensive. Allow several minutes and at least 300 MB for the two compressed execution logs and outputs. It uses run 0 on `random_2400_0.5_01`, seed 20261014, a 20 Hz update rate, 50 m neighborhood, 25 m separation guard and fixed priorities. The `--bases 4` option performs a different, exploratory nearest-corner reassignment.

`decc.codec` decodes each saved allocation packet, evaluates lossless representations and records the selected payload sizes. `decc.report` rebuilds Table 4 from the stored codec audit, the execution summaries and the actual candidate file lengths. A cache entry comprises a 25-byte state and a 24-byte proposed movement. These values measure encoded application payloads and exclude protocol overhead, runtime memory and radio retransmissions.

`decc.validate_mission` checks generated packet counts, byte lengths, hashes, speed, task service and landings. It validates each newly produced log against its own summary. To check against the archived run, compare `message_log_sha256_uncompressed` in each new JSON with its counterpart in `data/communication/`. The full execution logs are intentionally generated on demand.

## Generating new examples

```bash
python generation/targets.py --coverage 0.5 --seed 42
python generation/UAV_plans/PlanGeneration.py --agents 4 --seed 42
python -m decc.epos --method DECC-UAV --preview
```

The first two commands create independent examples under `outputs/generated/`. The candidate generator reads `generation/conf/generation.properties`. Its plan count is `planNum × groupsNum`, currently 32 × 5. It chooses up to four cells, orders visits using the route model, computes flight cost and distributes 24 dwell units. A scalar bisection fallback is provided when SciPy is absent. The original random state is unavailable. The third command inspects an archived solver input and does not import those new examples. For a full archived-case run, see [EPOS.md](EPOS.md).

## Appendix diagnostics

`python -m decc.recompute_diagnostics` labels consecutive occupancy lasting at least three slots as hovering. Shorter intervals count as flight. A cell-slot with two or more flying UAVs contributes one flight–flight event. Flight–hover counts are available as either one per mixed cell-slot or one per flying/hovering pair. Each continuous overlap of at least two hovering UAVs contributes one hover–hover episode per cell. The figures use the pair-based flight–hover version.
