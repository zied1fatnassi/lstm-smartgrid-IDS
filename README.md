# CICIDS2017 Coverage-Split IDS Project

This project trains and compares three intrusion-detection models on **CICIDS2017**:
1. MLP
2. Tabular Transformer (for numeric tabular features, not NLP text)
3. XGBoost

All three use the same split:
1. Train: Monday + Tuesday + Wednesday
2. Validation: Thursday Morning (WebAttacks)
3. Test: Thursday Afternoon (Infilteration)

## 1) Beginner Quick Start (Windows)

### Step 1. Install prerequisites
1. Install Git: https://git-scm.com/download/win
2. Install Python 3.12+ (64-bit): https://www.python.org/downloads/
3. During Python setup, enable: `Add Python to PATH`

### Step 2. Clone the repository
```powershell
git clone https://github.com/zied1fatnassi/lstm-smartgrid-IDS.git
cd lstm-smartgrid-IDS
```

### Step 3. Create and activate virtual environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Step 4. Install dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 5. Put dataset files in the expected folder
Create this folder if missing:
```powershell
mkdir data\TrafficLabelling
```

Copy CICIDS2017 CSV files there (exact filenames expected by scripts):
1. `Monday-WorkingHours.pcap_ISCX.csv`
2. `Tuesday-WorkingHours.pcap_ISCX.csv`
3. `Wednesday-workingHours.pcap_ISCX.csv`
4. `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`
5. `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv`

Optional Friday files (used only if you change split config):
1. `Friday-WorkingHours-Morning.pcap_ISCX.csv`
2. `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`
3. `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`

### Step 6. Run a smoke test
```powershell
.\.venv\Scripts\python.exe src\run_cicids2017_binary_benchmark.py --epochs 0 --batch_size 8192 --threshold_strategy f1 --seed 42 --run_id quickcheck
```

### Step 7. Launch the visual dashboard
```powershell
.\.venv\Scripts\python.exe src\serve_cicids_dashboard.py --host 127.0.0.1 --port 8765
```
Open:
1. `http://127.0.0.1:8765/dashboard`

## 2) Why Transformer Is Tabular (Not NLP)

This dataset is structured network-flow telemetry (numeric tabular features), not language tokens.
The transformer implementation is a **tabular transformer**:
1. Feature tokenization
2. Positional embedding for feature index
3. Multi-head self-attention blocks
4. Pooling + MLP head for binary classification

## 3) Main Commands

### Train MLP
```powershell
.\.venv\Scripts\python.exe src\train_cicids2017_binary_mlp_coveragesplit.py
```

### Train Transformer
```powershell
.\.venv\Scripts\python.exe src\train_cicids2017_binary_transformer_coveragesplit.py
```

### Train XGBoost
```powershell
.\.venv\Scripts\python.exe src\train_cicids2017_binary_xgboost_coveragesplit.py
```

### Run all models in one benchmark
```powershell
.\.venv\Scripts\python.exe src\run_cicids2017_binary_benchmark.py --epochs 12 --batch_size 2048 --threshold_strategy f1 --seed 42
```

## 4) CLI Options

Shared options for all model scripts:
1. `--data_dir` (default: `data/TrafficLabelling`)
2. `--epochs` (default: `12`)
3. `--batch_size` (default: `2048`)
4. `--threshold_strategy` one of `f1|recall80|youden|fixed` (default: `f1`)
5. `--fixed_threshold` (used only with `fixed`, default: `0.5`)
6. `--seed` (default: `42`)
7. `--fail_on_missing_ratio` (default: `0.1`)
8. `--run_id` optional explicit run identifier

Transformer-only options:
1. `--d_model` (default: `64`)
2. `--num_heads` (default: `4`)
3. `--ff_dim` (default: `128`)
4. `--n_blocks` (default: `3`)
5. `--dropout` (default: `0.2`)

## 5) What Gets Generated

Each model run creates:
1. `reports/cicids2017_binary_<model>_coveragesplit_<run_id>/run.log`
2. `summary_report.md`
3. `summary_report_with_figures.pdf`
4. `run_manifest.json`
5. `run_config.json`
6. Metrics/plots/CSV diagnostics

Benchmark run creates:
1. `reports/cicids2017_binary_benchmark_<run_id>/benchmark_summary.csv`
2. `benchmark_summary.md`
3. `benchmark_summary_with_figures.pdf`
4. `benchmark_manifest.json`
5. per-model logs (`mlp.log`, `transformer.log`, `xgboost.log`)

Stable model artifacts are kept in:
1. `models/` as latest stable paths
2. plus timestamped/versioned copies per run

## 6) Dashboard Features (EN/FR)

The dashboard provides:
1. Single-model run launcher
2. Full benchmark launcher
3. Job status + log tail
4. Runs list with drill-down
5. Metrics cards and threshold tables
6. Embedded figure previews
7. Direct artifact links (MD/PDF/CSV/images)
8. English/French toggle

## 7) Threshold Strategies

1. `f1`: choose validation threshold maximizing F1
2. `recall80`: max precision under recall >= 0.80 (fallback to F1)
3. `youden`: maximize `TPR - FPR`
4. `fixed`: use exact `--fixed_threshold`

Recommended default: `--threshold_strategy f1`

## 8) Common Problems and Fixes

### A) Dataset not found
Symptom: `FileNotFoundError` for split patterns  
Fix: ensure CSVs are inside `data/TrafficLabelling/` with expected names.

### B) Large missing-feature ratio
Symptom: fail-fast schema error  
Fix:
1. Verify correct CICIDS CSV files
2. Ensure CSV delimiter is comma
3. Ensure file headers are intact

### C) TensorFlow memory issues (Transformer)
Symptom: `ResourceExhaustedError` / OOM  
Fix:
1. Reduce `--batch_size`
2. Reduce transformer size (`--d_model`, `--ff_dim`, `--n_blocks`)
3. Close other memory-heavy processes

### D) oneDNN informational logs
This message is informational and not a failure:
`oneDNN custom operations are on...`

## 9) Project Structure

1. `src/train_cicids2017_binary_mlp_coveragesplit.py` - MLP training
2. `src/train_cicids2017_binary_transformer_coveragesplit.py` - transformer training
3. `src/train_cicids2017_binary_xgboost_coveragesplit.py` - XGBoost training
4. `src/run_cicids2017_binary_benchmark.py` - multi-model benchmark
5. `src/serve_cicids_dashboard.py` - local dashboard server
6. `src/utils/data_io.py` - robust CSV parsing + header normalization
7. `src/utils/metrics.py` - threshold selection + metric helpers
8. `src/utils/coverage_pipeline.py` - shared data/eval/report pipeline
9. `src/web/dashboard/` - frontend (HTML/CSS/JS)

## 10) How To Start Working (New Contributor)

1. Create a branch:
```powershell
git checkout -b feature/my-change
```
2. Make changes in `src/`
3. Run a smoke benchmark:
```powershell
.\.venv\Scripts\python.exe src\run_cicids2017_binary_benchmark.py --epochs 0 --batch_size 8192 --threshold_strategy f1 --seed 42 --run_id smoke_feature
```
4. Review `reports/` outputs
5. Commit and push your branch

## 11) Important Git Note

Raw dataset CSVs, `models/`, `reports/`, and `.venv/` are intentionally ignored by git:
1. they are very large
2. they are machine-specific artifacts
3. GitHub size limits would reject large CSV/model files

The code and configuration are versioned; data is placed locally in `data/TrafficLabelling/`.
