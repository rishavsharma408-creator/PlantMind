# TEP benchmark and live replay

The benchmark settings are frozen in `config/experiment_settings.json`: the same Isolation Forest (300 trees, seed 42), scaler, threshold, and 5-of-8 persistence rule are used for every scenario. The score threshold is fixed at `0.013775970914276021`, calibrated as the 99th percentile of the first 480 samples in the independent normal `d00_te.dat` run. The runner verifies the recalculated calibration value matches this frozen number before scoring.

The detector is fit on `d00.dat`. It evaluates the remaining 480 normal samples plus each selected fault test run. Each fault test run begins with 160 normal samples before the simulated disturbance. The checked scenarios are Faults 1, 3, 4, and 6.

For a detected event, the runner takes the last 8 samples at the first persistent alarm, ranks the 52 `XMEAS`/`XMV` tags by absolute standardized shift from the normal training baseline, and sends those tag summaries to the local Ollama API at `127.0.0.1:11434`. It does not send raw plant files or connect to any plant system. The screen presents two ranked cause hypotheses, their supporting tags, and two tag-specific operator checks for each cause. Percentages are subjective relative estimates normalized to 100; they are not calibrated probabilities. The checks are limited to reviewing existing tag trends and alarm history. The output is a hypothesis based on correlations, not a root-cause determination or operating instruction.

Run all configured faults:

```powershell
.\.venv\Scripts\python.exe .\src\tep_isolation_forest.py
```

Run only Faults 3, 4, and 6:

```powershell
.\.venv\Scripts\python.exe .\src\run_tep_benchmarks.py --faults 3 4 6
```

Start the local animated replay screen:

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\src\monitor_app.py --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501`, select a simulated fault, and press **Play**. The screen advances through TEP samples and shows the persistent alarm, top tag shifts, and local Ollama diagnostic when it reaches the event.
