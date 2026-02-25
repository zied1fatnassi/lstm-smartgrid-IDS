from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import logging
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any
from urllib.parse import parse_qs, urlparse


SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
STATIC_DIR = SRC_DIR / "web" / "dashboard"


MODEL_SCRIPT_MAP = {
    "mlp": SRC_DIR / "train_cicids2017_binary_mlp_coveragesplit.py",
    "transformer": SRC_DIR / "train_cicids2017_binary_transformer_coveragesplit.py",
    "xgboost": SRC_DIR / "train_cicids2017_binary_xgboost_coveragesplit.py",
}
BENCHMARK_SCRIPT = SRC_DIR / "run_cicids2017_binary_benchmark.py"


JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _new_job_id(prefix: str) -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def _json_response(handler: SimpleHTTPRequestHandler, payload: Any, status: int = 200) -> None:
    body = json.dumps(payload, indent=2, default=str).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _read_json_body(handler: SimpleHTTPRequestHandler) -> dict[str, Any]:
    length = int(handler.headers.get("Content-Length", "0"))
    raw = handler.rfile.read(length) if length > 0 else b"{}"
    if not raw:
        return {}
    return json.loads(raw.decode("utf-8"))


def _safe_report_dir_from_query(report_dir_value: str) -> Path:
    path = Path(report_dir_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    reports_resolved = REPORTS_DIR.resolve()
    if reports_resolved not in path.parents and path != reports_resolved:
        raise ValueError("report_dir must be inside reports/")
    return path


def _tail_text_file(path: Path, tail_lines: int = 200) -> str:
    if not path.exists():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-tail_lines:])


def _load_csv_rows(path: Path, max_rows: int = 200) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for i, row in enumerate(reader):
            rows.append(dict(row))
            if i + 1 >= max_rows:
                break
    return rows


def _list_runs() -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    if not REPORTS_DIR.exists():
        return runs

    for run_manifest in REPORTS_DIR.glob("cicids2017_binary_*_coveragesplit_*/run_manifest.json"):
        try:
            payload = json.loads(run_manifest.read_text(encoding="utf-8"))
        except Exception:
            continue
        report_dir = run_manifest.parent
        runs.append(
            {
                "type": "model_run",
                "model_type": payload.get("model_type"),
                "model_display_name": payload.get("model_display_name", payload.get("model_type")),
                "run_id": payload.get("run_id"),
                "report_dir": str(report_dir),
                "summary_md": payload.get("summary_md"),
                "summary_pdf": payload.get("summary_pdf"),
                "metrics_path": payload.get("metrics_path"),
                "mtime": report_dir.stat().st_mtime,
            }
        )

    for bench_manifest in REPORTS_DIR.glob("cicids2017_binary_benchmark_*/benchmark_manifest.json"):
        try:
            payload = json.loads(bench_manifest.read_text(encoding="utf-8"))
        except Exception:
            continue
        report_dir = bench_manifest.parent
        runs.append(
            {
                "type": "benchmark",
                "model_type": "benchmark",
                "model_display_name": "Benchmark",
                "run_id": payload.get("benchmark_id"),
                "report_dir": str(report_dir),
                "summary_md": payload.get("summary_md"),
                "summary_pdf": payload.get("summary_pdf"),
                "metrics_path": payload.get("summary_csv"),
                "mtime": report_dir.stat().st_mtime,
            }
        )

    runs.sort(key=lambda r: r["mtime"], reverse=True)
    return runs


def _load_run_detail(report_dir: Path) -> dict[str, Any]:
    run_manifest_path = report_dir / "run_manifest.json"
    benchmark_manifest_path = report_dir / "benchmark_manifest.json"
    if run_manifest_path.exists():
        manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        metrics_path = Path(manifest.get("metrics_path", report_dir / "metrics_test.json"))
        metrics = {}
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        threshold_candidates = _load_csv_rows(report_dir / "threshold_candidates_val.csv", max_rows=50)
        threshold_sweep = _load_csv_rows(report_dir / "threshold_sweep_test.csv", max_rows=50)
        return {
            "kind": "model_run",
            "manifest": manifest,
            "metrics": metrics,
            "threshold_candidates": threshold_candidates,
            "threshold_sweep": threshold_sweep,
        }

    if benchmark_manifest_path.exists():
        manifest = json.loads(benchmark_manifest_path.read_text(encoding="utf-8"))
        summary_csv = Path(manifest.get("summary_csv", report_dir / "benchmark_summary.csv"))
        summary_rows = _load_csv_rows(summary_csv, max_rows=100)
        return {
            "kind": "benchmark",
            "manifest": manifest,
            "summary_rows": summary_rows,
        }

    raise FileNotFoundError(f"No run manifest found in {report_dir}")


def _register_job(job: dict[str, Any]) -> None:
    with JOBS_LOCK:
        JOBS[job["job_id"]] = job


def _update_job(job_id: str, **kwargs: Any) -> None:
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(kwargs)


def _run_subprocess_job(job_id: str, command: list[str], log_path: Path) -> None:
    _update_job(job_id, status="running", started_at=_now_iso())
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            command,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            cwd=str(PROJECT_ROOT),
        )
        rc = proc.wait()
    status = "finished" if rc == 0 else "failed"
    _update_job(job_id, status=status, finished_at=_now_iso(), return_code=rc)


def _start_job(job_type: str, command: list[str]) -> dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    jobs_dir = REPORTS_DIR / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    job_id = _new_job_id(job_type)
    log_path = jobs_dir / f"{job_id}.log"
    job = {
        "job_id": job_id,
        "job_type": job_type,
        "command": command,
        "status": "queued",
        "created_at": _now_iso(),
        "started_at": None,
        "finished_at": None,
        "return_code": None,
        "log_path": str(log_path),
    }
    _register_job(job)
    thread = threading.Thread(target=_run_subprocess_job, args=(job_id, command, log_path), daemon=True)
    thread.start()
    return job


class DashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, directory=str(PROJECT_ROOT), **kwargs)

    def _handle_api_get(self, parsed) -> None:
        if parsed.path == "/api/runs":
            _json_response(self, {"runs": _list_runs()})
            return

        if parsed.path == "/api/run":
            query = parse_qs(parsed.query)
            report_dir_value = query.get("report_dir", [""])[0]
            if not report_dir_value:
                _json_response(self, {"error": "Missing report_dir query param."}, status=400)
                return
            try:
                report_dir = _safe_report_dir_from_query(report_dir_value)
                detail = _load_run_detail(report_dir)
                _json_response(self, detail)
            except Exception as exc:
                _json_response(self, {"error": str(exc)}, status=400)
            return

        if parsed.path == "/api/jobs":
            with JOBS_LOCK:
                jobs = list(JOBS.values())
            jobs.sort(key=lambda j: j["created_at"], reverse=True)
            _json_response(self, {"jobs": jobs})
            return

        if parsed.path == "/api/job_log":
            query = parse_qs(parsed.query)
            job_id = query.get("id", [""])[0]
            tail = int(query.get("tail", ["200"])[0])
            if not job_id:
                _json_response(self, {"error": "Missing id query param."}, status=400)
                return
            with JOBS_LOCK:
                job = JOBS.get(job_id)
            if not job:
                _json_response(self, {"error": f"Unknown job id: {job_id}"}, status=404)
                return
            text = _tail_text_file(Path(job["log_path"]), tail_lines=max(20, min(tail, 2000)))
            _json_response(self, {"job_id": job_id, "status": job["status"], "log": text})
            return

        _json_response(self, {"error": "Unknown API endpoint."}, status=404)

    def _handle_api_post(self, parsed) -> None:
        if parsed.path == "/api/train_single":
            body = _read_json_body(self)
            model = str(body.get("model", "mlp")).strip().lower()
            if model not in MODEL_SCRIPT_MAP:
                _json_response(self, {"error": f"Unsupported model: {model}"}, status=400)
                return
            run_id = body.get("run_id") or _new_job_id(model)
            command = [
                sys.executable,
                str(MODEL_SCRIPT_MAP[model]),
                "--data_dir",
                str(body.get("data_dir", "data/TrafficLabelling")),
                "--epochs",
                str(body.get("epochs", 1)),
                "--batch_size",
                str(body.get("batch_size", 2048)),
                "--threshold_strategy",
                str(body.get("threshold_strategy", "f1")),
                "--fixed_threshold",
                str(body.get("fixed_threshold", 0.5)),
                "--seed",
                str(body.get("seed", 42)),
                "--fail_on_missing_ratio",
                str(body.get("fail_on_missing_ratio", 0.1)),
                "--run_id",
                str(run_id),
            ]
            job = _start_job(job_type=f"train_{model}", command=command)
            _json_response(self, {"ok": True, "job": job}, status=201)
            return

        if parsed.path == "/api/train_benchmark":
            body = _read_json_body(self)
            run_id = body.get("run_id") or _new_job_id("benchmark")
            command = [
                sys.executable,
                str(BENCHMARK_SCRIPT),
                "--data_dir",
                str(body.get("data_dir", "data/TrafficLabelling")),
                "--epochs",
                str(body.get("epochs", 1)),
                "--batch_size",
                str(body.get("batch_size", 2048)),
                "--threshold_strategy",
                str(body.get("threshold_strategy", "f1")),
                "--fixed_threshold",
                str(body.get("fixed_threshold", 0.5)),
                "--seed",
                str(body.get("seed", 42)),
                "--fail_on_missing_ratio",
                str(body.get("fail_on_missing_ratio", 0.1)),
                "--run_id",
                str(run_id),
            ]
            job = _start_job(job_type="benchmark", command=command)
            _json_response(self, {"ok": True, "job": job}, status=201)
            return

        _json_response(self, {"error": "Unknown API endpoint."}, status=404)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path.startswith("/api/"):
            self._handle_api_get(parsed)
            return
        if parsed.path in ("/", "/dashboard"):
            self.path = "/src/web/dashboard/index.html"
        elif parsed.path.startswith("/dashboard/"):
            rel = parsed.path[len("/dashboard/") :]
            self.path = f"/src/web/dashboard/{rel}"
        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path.startswith("/api/"):
            self._handle_api_post(parsed)
            return
        _json_response(self, {"error": "POST not supported on this path."}, status=HTTPStatus.METHOD_NOT_ALLOWED)

    def log_message(self, fmt: str, *args: Any) -> None:
        return


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve local CICIDS benchmark dashboard.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(PROJECT_ROOT)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    STATIC_DIR.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    logging.info("Dashboard running on http://%s:%d/dashboard", args.host, args.port)
    logging.info("Project root served from: %s", PROJECT_ROOT)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
