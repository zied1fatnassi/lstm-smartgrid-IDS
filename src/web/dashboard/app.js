const I18N = {
  en: {
    title: "CICIDS2017 Coverage-Split Dashboard",
    subtitle: "Run training jobs and review benchmark reports",
    launcherTitle: "Run Launcher",
    labelModel: "Model",
    labelEpochs: "Epochs",
    labelBatch: "Batch Size",
    labelThr: "Threshold Strategy",
    labelFixed: "Fixed Threshold",
    labelSeed: "Seed",
    labelMissing: "Fail on Missing Ratio",
    labelData: "Data Dir",
    runSingle: "Run Selected Model",
    runBenchmark: "Run Full Benchmark (MLP + Transformer + XGBoost)",
    jobsTitle: "Jobs",
    logTitle: "Job Log",
    runsTitle: "Available Runs",
    refreshRuns: "Refresh Runs",
    detailTitle: "Run Detail",
    thresholdCandidatesTitle: "Threshold Candidates",
    thresholdSweepTitle: "Threshold Sweep",
    figuresTitle: "Figures",
    artifactsTitle: "Artifacts",
    statusQueued: "queued",
    statusRunning: "running",
    statusFinished: "finished",
    statusFailed: "failed",
  },
  fr: {
    title: "Tableau de bord CICIDS2017 Coverage-Split",
    subtitle: "Lancer les entrainements et consulter les rapports benchmark",
    launcherTitle: "Lanceur de run",
    labelModel: "Modele",
    labelEpochs: "Epoques",
    labelBatch: "Taille batch",
    labelThr: "Strategie de seuil",
    labelFixed: "Seuil fixe",
    labelSeed: "Seed",
    labelMissing: "Echec si ratio manquant",
    labelData: "Dossier des donnees",
    runSingle: "Lancer le modele selectionne",
    runBenchmark: "Lancer benchmark complet (MLP + Transformer + XGBoost)",
    jobsTitle: "Jobs",
    logTitle: "Log du job",
    runsTitle: "Runs disponibles",
    refreshRuns: "Rafraichir les runs",
    detailTitle: "Detail du run",
    thresholdCandidatesTitle: "Candidats de seuil",
    thresholdSweepTitle: "Balayage des seuils",
    figuresTitle: "Figures",
    artifactsTitle: "Artefacts",
    statusQueued: "en attente",
    statusRunning: "en cours",
    statusFinished: "termine",
    statusFailed: "echec",
  },
};

let currentLang = "en";
let selectedJobId = null;
let selectedRunDir = null;

function t(key) {
  return I18N[currentLang][key] || key;
}

function setText(id, key) {
  const el = document.getElementById(id);
  if (el) el.textContent = t(key);
}

function applyLanguage() {
  setText("title", "title");
  setText("subtitle", "subtitle");
  setText("launcher-title", "launcherTitle");
  setText("label-model", "labelModel");
  setText("label-epochs", "labelEpochs");
  setText("label-batch", "labelBatch");
  setText("label-thr", "labelThr");
  setText("label-fixed", "labelFixed");
  setText("label-seed", "labelSeed");
  setText("label-missing", "labelMissing");
  setText("label-data", "labelData");
  setText("run-single-btn", "runSingle");
  setText("run-benchmark-btn", "runBenchmark");
  setText("jobs-title", "jobsTitle");
  setText("log-title", "logTitle");
  setText("runs-title", "runsTitle");
  setText("refresh-runs-btn", "refreshRuns");
  setText("detail-title", "detailTitle");
  setText("threshold-candidates-title", "thresholdCandidatesTitle");
  setText("threshold-sweep-title", "thresholdSweepTitle");
  setText("figures-title", "figuresTitle");
  setText("artifacts-title", "artifactsTitle");
}

function toUrlPath(pathLike) {
  if (!pathLike) return "#";
  let p = String(pathLike).replace(/\\/g, "/");
  if (/^[a-zA-Z]:\//.test(p)) {
    const m = p.match(/(reports|src|models)\/.*/);
    p = m ? m[0] : p;
  }
  if (!p.startsWith("/")) p = `/${p}`;
  return encodeURI(p);
}

async function apiGet(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
  return r.json();
}

async function apiPost(url, body) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) {
    const txt = await r.text();
    throw new Error(`${r.status} ${r.statusText}: ${txt}`);
  }
  return r.json();
}

function renderTable(rows, containerId) {
  const wrap = document.getElementById(containerId);
  if (!wrap) return;
  if (!rows || rows.length === 0) {
    wrap.innerHTML = "<p>No data</p>";
    return;
  }

  const cols = Object.keys(rows[0]);
  let html = "<table><thead><tr>";
  cols.forEach((c) => (html += `<th>${c}</th>`));
  html += "</tr></thead><tbody>";

  rows.forEach((row) => {
    html += "<tr>";
    cols.forEach((c) => {
      html += `<td>${row[c] ?? ""}</td>`;
    });
    html += "</tr>";
  });
  html += "</tbody></table>";
  wrap.innerHTML = html;
}

function formatStatusBadge(status) {
  if (!status) return "";
  const s = String(status);
  if (s.includes("ok") || s.includes("finished")) return `<span class="badge-ok">${s}</span>`;
  if (s.includes("fail")) return `<span class="badge-fail">${s}</span>`;
  return s;
}

async function refreshRuns() {
  const data = await apiGet("/api/runs");
  const runs = data.runs || [];
  const rows = runs.map((r) => ({
    type: r.type,
    model: r.model_display_name || r.model_type,
    run_id: r.run_id,
    report_dir: r.report_dir,
    summary_pdf: `<a target="_blank" href="${toUrlPath(r.summary_pdf)}">open</a>`,
    action: `<button data-run-dir="${r.report_dir}" class="view-run-btn">view</button>`,
  }));
  const wrap = document.getElementById("runs-table-wrap");
  if (!rows.length) {
    wrap.innerHTML = "<p>No runs found.</p>";
    return;
  }
  let html = "<table><thead><tr>";
  Object.keys(rows[0]).forEach((k) => (html += `<th>${k}</th>`));
  html += "</tr></thead><tbody>";
  rows.forEach((r) => {
    html += "<tr>";
    Object.keys(r).forEach((k) => (html += `<td>${r[k]}</td>`));
    html += "</tr>";
  });
  html += "</tbody></table>";
  wrap.innerHTML = html;
  wrap.querySelectorAll(".view-run-btn").forEach((btn) => {
    btn.addEventListener("click", () => loadRunDetail(btn.dataset.runDir));
  });
}

async function refreshJobs() {
  const data = await apiGet("/api/jobs");
  const jobs = data.jobs || [];
  const rows = jobs.map((j) => ({
    job_id: j.job_id,
    type: j.job_type,
    status: formatStatusBadge(j.status),
    created_at: j.created_at,
    return_code: j.return_code ?? "",
    action: `<button data-job-id="${j.job_id}" class="view-job-btn">log</button>`,
  }));
  const wrap = document.getElementById("jobs-table-wrap");
  if (!rows.length) {
    wrap.innerHTML = "<p>No jobs yet.</p>";
    return;
  }
  let html = "<table><thead><tr>";
  Object.keys(rows[0]).forEach((k) => (html += `<th>${k}</th>`));
  html += "</tr></thead><tbody>";
  rows.forEach((r) => {
    html += "<tr>";
    Object.keys(r).forEach((k) => (html += `<td>${r[k]}</td>`));
    html += "</tr>";
  });
  html += "</tbody></table>";
  wrap.innerHTML = html;
  wrap.querySelectorAll(".view-job-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      selectedJobId = btn.dataset.jobId;
      await refreshJobLog();
    });
  });
}

async function refreshJobLog() {
  if (!selectedJobId) return;
  const data = await apiGet(`/api/job_log?id=${encodeURIComponent(selectedJobId)}&tail=250`);
  const log = document.getElementById("job-log");
  log.textContent = data.log || "";
}

async function startSingleRun() {
  const payload = {
    model: document.getElementById("model").value,
    epochs: Number(document.getElementById("epochs").value),
    batch_size: Number(document.getElementById("batch-size").value),
    threshold_strategy: document.getElementById("threshold-strategy").value,
    fixed_threshold: Number(document.getElementById("fixed-threshold").value),
    seed: Number(document.getElementById("seed").value),
    fail_on_missing_ratio: Number(document.getElementById("missing-ratio").value),
    data_dir: document.getElementById("data-dir").value,
  };
  const status = document.getElementById("launcher-status");
  status.textContent = "Submitting job ...";
  try {
    const out = await apiPost("/api/train_single", payload);
    status.textContent = `Job submitted: ${out.job.job_id}`;
    selectedJobId = out.job.job_id;
    await refreshJobs();
  } catch (err) {
    status.textContent = `Error: ${err.message}`;
  }
}

async function startBenchmarkRun() {
  const payload = {
    epochs: Number(document.getElementById("epochs").value),
    batch_size: Number(document.getElementById("batch-size").value),
    threshold_strategy: document.getElementById("threshold-strategy").value,
    fixed_threshold: Number(document.getElementById("fixed-threshold").value),
    seed: Number(document.getElementById("seed").value),
    fail_on_missing_ratio: Number(document.getElementById("missing-ratio").value),
    data_dir: document.getElementById("data-dir").value,
  };
  const status = document.getElementById("launcher-status");
  status.textContent = "Submitting benchmark job ...";
  try {
    const out = await apiPost("/api/train_benchmark", payload);
    status.textContent = `Benchmark submitted: ${out.job.job_id}`;
    selectedJobId = out.job.job_id;
    await refreshJobs();
  } catch (err) {
    status.textContent = `Error: ${err.message}`;
  }
}

function renderMetricsCards(metrics) {
  const wrap = document.getElementById("metrics-cards");
  if (!metrics || Object.keys(metrics).length === 0) {
    wrap.innerHTML = "<p>No metrics found.</p>";
    return;
  }
  const keys = ["accuracy", "precision_attack", "recall_attack", "f1_attack", "roc_auc", "pr_auc", "selected_threshold"];
  wrap.innerHTML = keys
    .filter((k) => k in metrics)
    .map((k) => {
      const val = Number(metrics[k]);
      const shown = Number.isFinite(val) ? val.toFixed(6) : String(metrics[k]);
      return `<div class="metric-card"><div class="k">${k}</div><div class="v">${shown}</div></div>`;
    })
    .join("");
}

function renderArtifacts(manifest) {
  const list = document.getElementById("artifacts-list");
  if (!manifest) {
    list.innerHTML = "<li>No manifest</li>";
    return;
  }
  const items = [];
  if (manifest.summary_md) items.push(["Summary MD", manifest.summary_md]);
  if (manifest.summary_pdf) items.push(["Summary PDF", manifest.summary_pdf]);
  if (manifest.metrics_path) items.push(["Metrics JSON", manifest.metrics_path]);
  if (manifest.threshold_candidates_val_csv) items.push(["Threshold candidates CSV", manifest.threshold_candidates_val_csv]);
  if (manifest.threshold_sweep_test_csv) items.push(["Threshold sweep CSV", manifest.threshold_sweep_test_csv]);
  if (manifest.classification_report_path) items.push(["Classification report", manifest.classification_report_path]);
  if (manifest.confusion_matrix_path) items.push(["Confusion matrix CSV", manifest.confusion_matrix_path]);
  if (manifest.model_stable_path) items.push(["Model stable", manifest.model_stable_path]);
  if (manifest.preprocess_stable_path) items.push(["Preprocess stable", manifest.preprocess_stable_path]);
  list.innerHTML = items
    .map(([name, path]) => `<li><a target="_blank" href="${toUrlPath(path)}">${name}</a> <code>${path}</code></li>`)
    .join("");
}

function renderFigures(manifest) {
  const wrap = document.getElementById("figures-wrap");
  const figs = manifest?.plots || {};
  const entries = Object.entries(figs);
  if (!entries.length) {
    wrap.innerHTML = "<p>No figures.</p>";
    return;
  }
  wrap.innerHTML = entries
    .map(([k, path]) => {
      const src = toUrlPath(path);
      return `<div class="figure-card"><h4>${k}</h4><a target="_blank" href="${src}"><img src="${src}" alt="${k}"></a></div>`;
    })
    .join("");
}

async function loadRunDetail(reportDir) {
  selectedRunDir = reportDir;
  const data = await apiGet(`/api/run?report_dir=${encodeURIComponent(reportDir)}`);
  const meta = document.getElementById("run-meta");
  if (data.kind === "benchmark") {
    meta.innerHTML = `<p><b>Benchmark:</b> ${data.manifest.benchmark_id}</p><p><code>${reportDir}</code></p>`;
    renderMetricsCards({});
    renderTable(data.summary_rows || [], "threshold-candidates-wrap");
    document.getElementById("threshold-sweep-wrap").innerHTML = "<p>Not applicable for benchmark aggregate.</p>";
    renderArtifacts(data.manifest);
    renderFigures({ plots: { benchmark_comparison: data.manifest.comparison_plot } });
    return;
  }

  const manifest = data.manifest || {};
  const metrics = data.metrics || {};
  meta.innerHTML = `
    <p><b>Model:</b> ${manifest.model_display_name || manifest.model_type || ""}</p>
    <p><b>Run ID:</b> ${manifest.run_id || ""}</p>
    <p><code>${reportDir}</code></p>
  `;
  renderMetricsCards(metrics);
  renderTable(data.threshold_candidates || [], "threshold-candidates-wrap");
  renderTable(data.threshold_sweep || [], "threshold-sweep-wrap");
  renderArtifacts(manifest);
  renderFigures(manifest);
}

function initLangButtons() {
  const enBtn = document.getElementById("lang-en");
  const frBtn = document.getElementById("lang-fr");
  enBtn.addEventListener("click", () => {
    currentLang = "en";
    enBtn.classList.add("active");
    frBtn.classList.remove("active");
    applyLanguage();
  });
  frBtn.addEventListener("click", () => {
    currentLang = "fr";
    frBtn.classList.add("active");
    enBtn.classList.remove("active");
    applyLanguage();
  });
}

async function init() {
  initLangButtons();
  applyLanguage();

  document.getElementById("run-single-btn").addEventListener("click", startSingleRun);
  document.getElementById("run-benchmark-btn").addEventListener("click", startBenchmarkRun);
  document.getElementById("refresh-runs-btn").addEventListener("click", refreshRuns);

  await refreshRuns();
  await refreshJobs();
  setInterval(async () => {
    await refreshJobs();
    await refreshJobLog();
  }, 4000);
}

init();
