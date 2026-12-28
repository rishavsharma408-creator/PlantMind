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
