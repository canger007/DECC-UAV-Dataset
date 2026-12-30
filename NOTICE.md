# Source acknowledgements and distribution notes

**Research project**  
How Collision-Aware Multi-UAV Coordination Influences Operational Performance  
Linshun Liu, Chuhao Qin and Evangelos Pournaras

## Included components

| Location | Origin and scope |
|---|---|
| `epos/src`, `epos/conf` and `epos/pom.xml` | Local research copy of [EPOS / I-EPOS](https://github.com/epournaras/EPOS). Original attribution, [license text](epos/license.txt), [setup notes](epos/UPSTREAM.md) and Maven dependency information are retained. |
| `epos/trace` | Experiment instrumentation for that source tree. The overlay records outgoing messages in `IterativeTreeAgent`, reads vectors in `FileVectorDataset`, and adds `CostTrace`. These changes are separate from the base source tree. |
| `mset/` | Offline collision, route and sensing modules from the local M-SET research project. See the [upstream documentation](https://github.com/TDI-Lab/M-SET-Documentation) and [included license](mset/LICENSE). The hardware stack is excluded. |
| `generation/` | Adapted local UAV route-generation and demand-generation scripts. The release uses repository-relative paths and a seedable command line. External project attribution should be retained when reusing these files. |
| `decc/` | Archived experiment logic and new Python interfaces for reading data, exporting inputs, reconstructing summaries and checking results. `replay.py` calls the offline M-SET components. |
| `data/` | Selected experiment records, compact candidate libraries, recorded messages and reference summaries. See [data provenance](docs/DATA.md). |

The third-party license texts and individual source notices apply to their respective components. This repository does not assign a new blanket license to the research code or data. Contact the authors for permissions beyond applicable licenses. Do not infer a right to redistribute the external solver binaries. No third-party JARs are distributed here.

The artifact excludes credentials, personal correspondence, location-specific deployments, aircraft serial numbers, firmware, account details and control applications. The plotting example uses local grid coordinates.
