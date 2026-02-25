# CICIDS2017 IDS Benchmark (MLP + Tabular Transformer + XGBoost)

This repository benchmarks intrusion detection models on CICIDS2017 using a robust, schema-safe pipeline and a local dashboard.  
It is designed for reproducible experiments and professor-facing reporting artifacts (plots, markdown summary, PDF summary, manifests).

This is a tabular ML project, not NLP. The transformer model is a tabular transformer over numeric network-flow features.

## Table of Contents
- [A) What Is This Project](#a-what-is-this-project)
- [B) Repository Layout](#b-repository-layout)
- [C) Quick Start (Windows CPU)](#c-quick-start-windows-cpu)
- [D) I Don't Want To Run Locally (Contribute Anyway)](#d-i-dont-want-to-run-locally-contribute-anyway)
- [E) Dataset Setup](#e-dataset-setup)
- [F) Commands Reference](#f-commands-reference)
- [G) Outputs and Artifacts](#g-outputs-and-artifacts)
- [H) Troubleshooting](#h-troubleshooting)
- [I) Optional GPU Acceleration (Advanced)](#i-optional-gpu-acceleration-advanced)
- [J) Full Clean Uninstall (Windows)](#j-full-clean-uninstall-windows)

## A) What Is This Project

This project trains and compares:
- `MLP`
- `Tabular Transformer`
- `XGBoost`

Default split used by all models:
- Train: Monday + Tuesday + Wednesday
- Validation: Thursday Morning (WebAttacks)
- Test: Thursday Afternoon (Infilteration)

Primary goals:
- Reproducible training and evaluation
- Strict schema alignment across train/val/test
- Easy report generation for review
- One-command benchmark plus local visual dashboard

## B) Repository Layout

- `src/train_cicids2017_binary_mlp_coveragesplit.py`: MLP training
- `src/train_cicids2017_binary_transformer_coveragesplit.py`: tabular transformer training
- `src/train_cicids2017_binary_xgboost_coveragesplit.py`: XGBoost training
- `src/run_cicids2017_binary_benchmark.py`: run all models and compare
- `src/serve_cicids_dashboard.py`: local dashboard server
- `src/utils/data_io.py`: robust CSV reading and column normalization
- `src/utils/metrics.py`: threshold and metric helpers
- `src/utils/coverage_pipeline.py`: shared coverage-split pipeline logic
- `src/web/dashboard/`: dashboard frontend files
- `data/TrafficLabelling/`: local CICIDS2017 CSV directory (not committed)
- `models/`: local model/preprocess artifacts (ignored by git)
- `reports/`: local run reports (ignored by git)

## C) Quick Start (Windows CPU)

Windows-first path. This requires only:
- Git
- Python 3.10+ (64-bit)

### 1) Clone

```powershell
git clone https://github.com/zied1fatnassi/lstm-smartgrid-IDS.git
cd lstm-smartgrid-IDS
```

### 2) Create and activate virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If blocked by PowerShell execution policy:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3) Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4) Create dataset folder

```powershell
New-Item -ItemType Directory -Force data\TrafficLabelling | Out-Null
```

Then copy required CICIDS2017 CSV files into `data\TrafficLabelling\` (see full list in section E).

### 5) Smoke run (fast check)

```powershell
.\.venv\Scripts\python.exe src\run_cicids2017_binary_benchmark.py --epochs 0 --batch_size 8192 --threshold_strategy f1 --seed 42 --run_id smoke_cpu
```

### 6) Full benchmark run

```powershell
.\.venv\Scripts\python.exe src\run_cicids2017_binary_benchmark.py --epochs 12 --batch_size 2048 --threshold_strategy f1 --seed 42 --run_id full_cpu
```

### 7) Launch dashboard

```powershell
.\.venv\Scripts\python.exe src\serve_cicids_dashboard.py --host 127.0.0.1 --port 8765
```

Open:
- `http://127.0.0.1:8765/dashboard`

Short Linux/macOS notes:
- Activate venv with `source .venv/bin/activate`
- Use `python3` if needed
- Paths use `/` (for example `data/TrafficLabelling`)

## D) I DON'T Want To Run Locally (Contribute Anyway)

You can still contribute without local Python/TensorFlow installs.

### Option 1: GitHub web edits (best for docs/small changes)

1. Open the file in GitHub UI.
2. Click edit (pencil icon).
3. Commit to a new branch.
4. Open a Pull Request.

### Option 2: GitHub Codespaces / remote dev

1. Open repo on GitHub.
2. Click `Code` then `Codespaces`.
3. Create a new codespace.
4. Run commands in the cloud terminal.

### Minimal PR flow

```text
Branch -> commit -> open PR -> describe change -> request review
```

Suggested basic checks before PR:
- For docs-only changes: verify markdown renders cleanly.
- For code changes (if any): run at least one smoke command from section C.

## E) Dataset Setup

Expected folder:
- `data/TrafficLabelling`

Required filenames for default coverage split:
- `Monday-WorkingHours.pcap_ISCX.csv`
- `Tuesday-WorkingHours.pcap_ISCX.csv`
- `Wednesday-workingHours.pcap_ISCX.csv`
- `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`
- `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv`

Optional Friday files:
- `Friday-WorkingHours-Morning.pcap_ISCX.csv`
- `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`
- `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`

Important:
- Dataset files are large and intentionally not committed to git.
- `data/TrafficLabelling/.gitkeep` exists only to keep the folder tracked.

## F) Commands Reference

### Train MLP

```powershell
.\.venv\Scripts\python.exe src\train_cicids2017_binary_mlp_coveragesplit.py --epochs 12 --batch_size 2048 --threshold_strategy f1 --seed 42 --run_id mlp_run
```

### Train Transformer

```powershell
.\.venv\Scripts\python.exe src\train_cicids2017_binary_transformer_coveragesplit.py --epochs 12 --batch_size 2048 --threshold_strategy f1 --seed 42 --run_id transformer_run
```

### Train XGBoost

```powershell
.\.venv\Scripts\python.exe src\train_cicids2017_binary_xgboost_coveragesplit.py --threshold_strategy f1 --seed 42 --run_id xgb_run
```

### Run full benchmark

```powershell
.\.venv\Scripts\python.exe src\run_cicids2017_binary_benchmark.py --epochs 12 --batch_size 2048 --threshold_strategy f1 --seed 42 --run_id benchmark_run
```

### Launch dashboard

```powershell
.\.venv\Scripts\python.exe src\serve_cicids_dashboard.py --host 127.0.0.1 --port 8765
```

### Shared CLI options

- `--data_dir` (default: `data/TrafficLabelling`)
- `--epochs` (default: `12`, where applicable)
- `--batch_size` (default: `2048`, where applicable)
- `--threshold_strategy` one of `f1|recall80|youden|fixed`
- `--fixed_threshold` used when strategy is `fixed`
- `--seed` (default: `42`)
- `--run_id` custom run identifier
- `--fail_on_missing_ratio` schema fail-fast ratio

Transformer additional options:
- `--d_model`
- `--num_heads`
- `--ff_dim`
- `--n_blocks`
- `--dropout`

## G) Outputs/Artifacts

Per-model run output folder:
- `reports/cicids2017_binary_<model>_coveragesplit_<run_id>/`

Typical files:
- `run.log`: full execution log
- `summary_report.md`: human-readable summary
- `summary_report_with_figures.pdf`: shareable report PDF
- `metrics_test.json`: key test metrics
- `threshold_candidates_val.csv`: validation threshold candidates
- `threshold_sweep_test.csv`: test threshold sweep
- `confusion_matrix_test.csv`: confusion matrix
- `run_manifest.json`: machine-readable artifact index and metadata

Benchmark output folder:
- `reports/cicids2017_binary_benchmark_<run_id>/`

Key files:
- `benchmark_summary.csv`
- `benchmark_summary.md`
- `benchmark_summary_with_figures.pdf`
- `benchmark_manifest.json`

Model artifacts:
- Stable/latest artifacts are saved in `models/`
- Versioned copies are stored per run

## H) Troubleshooting

### PowerShell cannot activate venv

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### `FileNotFoundError` for dataset files

Checklist:
- Confirm files are in `data/TrafficLabelling`
- Confirm filenames match section E exactly
- Confirm CSV extension is `.csv`

### `ResourceExhaustedError` / OOM (usually Transformer)

Try one or more:
- Reduce `--batch_size` (for example `1024`, `512`, `256`)
- Reduce transformer size (`--d_model`, `--ff_dim`, `--n_blocks`)
- Run fewer concurrent apps

Example reduced run:

```powershell
.\.venv\Scripts\python.exe src\train_cicids2017_binary_transformer_coveragesplit.py --epochs 4 --batch_size 512 --d_model 32 --ff_dim 64 --n_blocks 2 --seed 42 --run_id transformer_small
```

### oneDNN logs appear during TensorFlow startup

`oneDNN custom operations are on...` is informational and expected. It is not a failure.

## I) (Optional) GPU Acceleration Notes

This section is optional and advanced.

- CPU path in section C is the default and easiest route.
- If using GPU, install versions that match the TensorFlow requirements for your TensorFlow build.
- Avoid mixing incompatible CUDA/cuDNN/toolkit versions.
- Verify in your venv:

```powershell
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

If GPU is not detected, return to CPU path and keep working while you debug GPU setup separately.

## J) Full Clean Uninstall (Windows) - Remove TensorFlow/CUDA/Local Tooling

Use this if you want to remove all local ML environment pieces after pushing code.

### 1) Delete project virtual environment

From repo root:

```powershell
deactivate
Remove-Item -Recurse -Force .venv
```

### 2) Optional: clear local Python package caches

```powershell
pip cache purge
```

If `pip` is not on PATH, use:

```powershell
python -m pip cache purge
```

### 3) Optional: remove generated local artifacts

```powershell
Remove-Item -Recurse -Force models,reports,tmp -ErrorAction SilentlyContinue
```

### 4) Optional: uninstall CUDA Toolkit and cuDNN

Use Windows `Settings -> Apps -> Installed apps` and uninstall NVIDIA CUDA Toolkit entries and cuDNN packages if present.

You can also list installed NVIDIA/CUDA packages from PowerShell:

```powershell
Get-Package | Where-Object { $_.Name -match "CUDA|NVIDIA|cuDNN" } | Select-Object Name, Version
```

Then uninstall specific packages:

```powershell
Get-Package -Name "*CUDA*" | Uninstall-Package
```

### 5) Optional: clean user PATH entries that reference CUDA

Review PATH:

```powershell
[Environment]::GetEnvironmentVariable("Path","User").Split(";") | Where-Object { $_ -match "CUDA|NVIDIA" }
```

Remove/edit those entries manually via:
- `System Properties -> Advanced -> Environment Variables`

### 6) Keep NVIDIA display driver unless you intentionally want it removed

Do not uninstall the NVIDIA display/graphics driver unless you explicitly want to remove GPU graphics support.  
Removing it can affect display output, gaming, and desktop acceleration.

### 7) Verify removal

TensorFlow import should fail outside any previous venv:

```powershell
python -c "import tensorflow as tf; print(tf.__version__)"
```

`nvcc` should be missing if CUDA toolkit was removed:

```powershell
nvcc --version
```

`nvidia-smi` behavior:
- If driver remains installed, `nvidia-smi` may still work.
- If driver removed, `nvidia-smi` will fail.

```powershell
nvidia-smi
```
