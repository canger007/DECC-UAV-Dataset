# DECC-UAV · Collision-aware multi-UAV coordination

Research code and experimental data for **How Collision-Aware Multi-UAV Coordination Influences Operational Performance**  
Linshun Liu, Chuhao Qin and Evangelos Pournaras

A fleet of UAVs must share sensing work across a map. Two sets of routes can provide similar observation time and still bring different numbers of UAVs into the same places at the same time. This project studies how accounting for that overlap during decentralized task allocation affects potential collisions, sensing efficiency and energy use.

**Start here** · [Data dictionary](docs/DATA.md) · [Reproduction guide and limitations](docs/REPRODUCIBILITY.md) · [I-EPOS setup](docs/EPOS.md) · [Attribution](NOTICE.md)

> **Scope of the archive**  
> The analysis scripts reproduce the plotted statistics from saved results. The available 128-UAV solver logs use 160 plans and 15 iterations. The manuscript's setup table lists 80 and 40. The saved sensing percentages also differ from fresh route-based calculations. The [reproduction guide](docs/REPRODUCIBILITY.md) documents the affected records and provides commands to inspect both calculations. Preserve this distinction when using the data.

## Run the analysis

Use a terminal in the repository root with Python 3.11 or 3.12. The default workflow runs locally on a CPU. It needs no drone hardware, Java runtime, network service or API credentials after the packages are installed.

```bash
python -m venv .venv
```

Activate the environment using `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. You can also run `.venv\Scripts\python.exe` directly on Windows.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m decc
```

Results appear in [`outputs/`](#what-each-command-produces). Each run overwrites its own derived files. Input data remain unchanged. Use `python -m decc --full` to also check all 20,480 occupancy vectors, reconstruct the Appendix C summaries and replay the allocation packet codec. The optional 20 Hz mission simulator and Java solver have [separate commands](docs/REPRODUCIBILITY.md).

### Eight-UAV example

![Eight UAVs leaving four bases and returning as sensing demand falls. The panels compare DECC-UAV and the baseline at four points in their missions.](docs/trajectory.png)

Squares mark the four bases. A colored dot marks each UAV's position and arrows show flight direction. Cells become lighter as demand is met. The two runs use their own normalized time axis. This figure illustrates one small scenario, separate from the 128-UAV comparison.

## What each command produces

Run any row independently from the root. The PDF layouts use portable fonts and may differ from the final typeset artwork.

| Paper item | Command | Main output in `outputs/` |
|---|---|---|
| Fig. 3 · two example demand maps | `python -m decc.report` | `fig3.pdf` |
| Fig. 4 · normalized planning metrics | `python -m decc.planning` | `fig4.pdf`, `fig4_values.csv` |
| Fig. 5 · performance at matched sensing efficiency | `python -m decc.matched` | `fig5.pdf`, `matched/analysis.json` |
| Fig. 6 · eight-UAV route replay | `python -m decc.trajectory` | `fig6.pdf`, `trajectory.png`, `fig6_remaining.csv` |
| Fig. 7 · before and after artificial potential field (APF) adjustment | `python -m decc.deployment` | `fig7a.pdf`, `fig7b.pdf`, `fig7c.pdf`, `fig7_points.csv` |
| Table 4 · communication and storage | `python -m decc.report` | `table4.csv` |
| Table 5 · field totals and planned visits | `python -m decc.report` | `table5_totals.csv`, `outdoor_planned_visits.csv` |
| Four-UAV planning model | `python -m decc.outdoor_model` | `outdoor_model.csv` |
| Appendix C · collision types | `python -m decc.diagnostics` | `appendix_C1.pdf`, `appendix_C2.pdf` |
| Appendix C · recompute from choices | `python -m decc.recompute_diagnostics` | `diagnostics_by_map.csv` |
| Pre-APF sensing cross-check | `python -m decc.audit` | `sensing_audit.csv` |

Figs. 1–2 are explanatory artwork. Figs. 8–9 combine field imagery and waypoint illustrations. This distribution provides grid-level plans and aggregate field results. It excludes the location imagery, exact GPS traces, flight-controller exports and identifiable field records.

## How the experiment fits together

1. **Generate demand and routes.** A demand grid records how much sensing each cell requires. A candidate specifies visited cells, their order, dwell times and a cost. The generation scripts create fresh examples. The archive supplies the original candidates for replay.
2. **Encode alternatives.** The baseline stores a sensing vector per candidate. DECC-UAV stores cell occupancy over time. Both libraries use the same agent and candidate indices.
3. **Select one candidate per UAV.** I-EPOS coordinates choices over a tree. The optional Java workflow exports the libraries and target, runs a compatible solver and compares its choices against recorded iterations.
4. **Replay and evaluate.** The M-SET subset evaluates selected routes and optionally runs APF adjustment. A separate paired simulator measures communication and storage. Plotting scripts use the archived records so that a fresh stochastic run never replaces a historical result.

## Quick numerical checks

| Check | Expected |
|---|---|
| Main comparison | 42 maps × 10 runs × 2 methods × 2 stages = 1,680 rows |
| Saved pre-APF choices | 420 baseline and 290 DECC-UAV runs |
| Fig. 4 mean relative improvement across the five coverage levels | Risk 69.054%, energy proxy 16.916%, sensing −2.718% |
| Fig. 5 | 420 run pairs, 58 matched, 54 in plotted bins |
| Fig. 6 | Eight demand snapshots, each with 64 cells |
| Communication experiment | 3,811 allocation messages for each method |
| Appendix C | 40,000 final selections, 2,000 map summaries and 40 grouped rows |

The percentages in the Fig. 4 row are computed on **log-normalized measures**. The risk field is a distance ratio. Event counts are separate. The computational energy measure uses flight and hover duration per UAV. The outdoor battery measure uses percentage points. See [metric definitions](docs/DATA.md#metrics).

## Repository layout

```text
data/          Input records, reference values and SHA-256 checksums
decc/          Readers, encoders, replays, checks, plots and command entry points
generation/    Candidate-route and demand-generation scripts
epos/          I-EPOS Java source, configurations and optional trace instrumentation
mset/          Offline collision and sensing modules used in the replay
docs/          Reproduction limits, formats, Java instructions and example plot
tests/         Local regression and data-integrity tests
```

## Citation and reuse

Please cite the manuscript and identify the exact repository commit used in your analysis. A [citation file](CITATION.cff) is included. The upstream I-EPOS and M-SET components retain their own license files. Read [NOTICE.md](NOTICE.md) before redistributing code or data. The repository contains offline research software. It provides no aircraft control interface or flight-safety guarantee.
