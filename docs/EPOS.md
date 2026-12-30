# Running the optional I-EPOS solver

All commands start at the repository root with the Python environment activated. The analysis and archived replays work without Java. This page is for readers who want to rerun the optimization or instrument the communication tree.

## Export a case

```bash
python -m decc.epos --method DECC-UAV --preview
python -m decc.epos --method Baseline --case random_2400_0.5_01
python -m decc.epos --method DECC-UAV --case random_2400_0.5_01
```

Preview exports two candidate files in a separate directory for format inspection. A full export creates 128 files of 160 lines for each method. Each line contains `cost:comma-separated-values`. Files appear under `outputs/epos/<case>/<method>/datasets/`. The output directory also contains the matching target, `conf/epos.properties`, logging configuration and a log directory. Allow at least 2 GB of free disk for the paired example. The expanded occupancy text alone is roughly 1 GB.

The exported configurations reproduce **one simulation**, run 0. Archived server batches contained ten runs. The solver reads 256 values per baseline candidate or 24,576 per DECC-UAV candidate. The archived comparison uses two children per internal node, RSS global cost and zero local and fairness weights. See [the configurations](../epos/configs) and [the recorded batch parameters](../data/main/configs.csv).

## Dependencies and Java source

The Java source snapshot is under [epos/src/main/java](../epos/src/main/java). The entry point is `experiment.IEPOSExperiment`. The original local Maven project is included. It requires three external ProtoPeer libraries. Obtain a compatible [I-EPOS distribution](https://github.com/epournaras/EPOS) or use an existing authorized build. The archive omits all binary dependencies and assembled JARs. The [upstream dependency note](../epos/src/main/resources/lib/readme-maven.txt) gives the Maven coordinates for `ProtoPeer.jar`, `DSUtil.jar` and `TreeGateway.jar`.

Two options are available.

- Supply a compatible bundled Java 8 JAR containing the solver and its dependencies. Pass its path to `--jar`. This is the path tested on the paired example.
- To build from the supplied sources, install the three libraries into your local Maven repository as directed by the dependency note. Then run `mvn -f epos/pom.xml -DskipTests package`. Check the generated filename under `epos/target/` and use the shaded JAR. A clean Maven build depends on external artifact availability.

The following examples assume you placed your compatible JAR at `tools/epos.jar`. Substitute its actual path if needed. Only run software from a trusted source. The wrapper allocates up to 6 GB of Java heap.

```bash
python -m decc.epos --method Baseline --jar tools/epos.jar
python -m decc.epos --method DECC-UAV --jar tools/epos.jar
```

The wrapper reads the newest solver output and compares all run-0 selections with the archived rows if available. Logs for some DECC-UAV maps are missing. A new run on those maps is an independent experiment.

## Record allocation messages

The optional overlay in [epos/trace](../epos/trace) instruments outgoing tree messages and uses a faster vector parser. It contains two classes with the same fully qualified names as the base solver. Compile them into a separate output directory. Place the overlay first on the runtime class path using `--trace`.

```bash
mkdir outputs/trace
javac -encoding UTF-8 -cp tools/epos.jar -d outputs/trace epos/trace/agent/CostTrace.java epos/trace/agent/IterativeTreeAgent.java epos/trace/agent/dataset/FileVectorDataset.java
python -m decc.epos --method Baseline --jar tools/epos.jar --trace outputs/trace
python -m decc.epos --method DECC-UAV --jar tools/epos.jar --trace outputs/trace
```

Run the export first so `outputs/` exists. Skip `mkdir` if the directory already exists. Each run writes `messages.csv` and `messages.bin` inside its case and method directory. A repeated run overwrites these trace files.

For `random_2400_0.5_01`, the instrumented local Java 8 run reproduced all 15 archived iterations and both uncompressed packet streams byte for byte. It emitted 3,811 allocation packets per method. The uncompressed packet lengths printed by Java differ from the adaptive codec sizes in Table 4. To audit those sizes using the stored packets, run `python -m decc.codec`.
