# PlantMind

Plant Alarm Diagnostics tool.

Local industrial diagnostics development workspace. Plant data, downloaded datasets, generated reports, and model files stay outside version control.

## Development setup

- Python 3.12 virtual environment: `.venv`
- CUDA PyTorch: see `requirements-gpu.txt` (CUDA 13.0 wheel)
- Local model runner: Ollama, with `qwen3:8b` pulled locally
- Local web interface stack: Streamlit and FastAPI
- Benchmark: Tennessee Eastman Process anomaly detection experiment

Install project packages from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-gpu.txt
```

Run the fixed-settings benchmark for Faults 1, 3, 4, and 6:

```powershell
.\.venv\Scripts\python.exe .\src\tep_isolation_forest.py
```

Run only Faults 3, 4, and 6:

```powershell
.\.venv\Scripts\python.exe .\src\run_tep_benchmarks.py --faults 3 4 6
```

Start the local moving benchmark screen:

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\src\monitor_app.py --server.address 127.0.0.1
```

Ollama is local at `http://127.0.0.1:11434`; the configured model is `qwen3:8b`. The event diagnostic sends the top TEP tag shifts only to that local endpoint. The screen shows two ranked cause hypotheses with subjective, uncalibrated percentages, their supporting tags, and operator checks limited to existing trends and alarm history.

Never put real plant data, secrets, or generated diagnostic reports in Git.

## Copper line simulator

The local simulator is a separate project track from the frozen TEP benchmark.
It models a primary crusher, three parallel concentrator lines, a furnace and
off-gas filter train, and an electrorefining tankhouse. The first version is a
representative software simulation with operator-injected faults; its process
values are not site operating instructions.

Start the simulator:

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\src\copper_sim_app.py --server.address 127.0.0.1
```

The simulator emits telemetry and native-style alarms separately from injected
fault ground truth. It has no diagnostic-controller or equipment-command
interface. See [the copper simulator design](docs/copper-simulation-design.md)
for the process layout, initial fault library, and data-moat boundary.

Use **Start plant** and **Stop plant** in the sidebar to control minute-by-minute
simulation. Inject one of the listed faults, choose a concentrator line when
needed, and clear the fault when finished. The app previews recent operating
records and saves a complete all-tag CSV locally under
`reports/copper_sessions/`; reset starts a new log.

When a persistent anomaly is active, click **Analyze current telemetry with
Qwen**. Its prompt contains up to 24 chronological samples for every monitored
tag plus an equipment/tag map (for example, `CB-1` is the crusher transfer
belt) and operator-reviewed notes saved through the local interview. It does
not receive fault IDs, candidate fault labels, alarm records, or detector
scores. The probabilities are relative estimates, not calibrated plant
probabilities.

The **Teach PlantMind about this plant** interview asks one local Qwen question
at a time about a selected equipment item or tag. Operator answers are saved
locally and can be included in later diagnosis prompts. This builds a plant
profile; it does not silently modify Qwen's model weights.

The read-only analyzer is part of the simulator screen. To run the zero-shot
Qwen comparison over all configured fault injections:

```powershell
.\.venv\Scripts\python.exe .\src\run_copper_fault_trials.py
```

This fits the Isolation Forest and per-tag shift baseline on normal-only simulated data. Qwen is not
fine-tuned; the default comparison is closed-set with a candidate catalog and
native alarms. For a stricter open-world check, omit both:

```powershell
.\.venv\Scripts\python.exe .\src\run_copper_fault_trials.py --open-world
```

Run the same blinded prompt on normal-only windows to inspect forced guesses:

```powershell
.\.venv\Scripts\python.exe .\src\run_copper_fault_trials.py --normal-control
```

Trial reports are written under ignored `reports/`. The batch runner retains a
closed-set evaluation option for comparison; candidate names and semantic
alarm codes can reveal a label directly, so its accuracy is not evidence that
Qwen independently learned fault signatures. The live screen uses the stricter
all-tag time-series prompt plus any saved operator-reviewed plant notes. The
normal-control run shows how a forced two-hypothesis prompt behaves without an
anomaly alarm.

For the proposed local adapter training workflow and the future read-only PI
Historian data path, see [the Qwen diagnosis training plan](docs/qwen-diagnosis-training-plan.md).
