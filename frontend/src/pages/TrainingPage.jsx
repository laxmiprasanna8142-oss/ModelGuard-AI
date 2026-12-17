import React, { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowRight,
  Award,
  Check,
  Cpu,
  Database,
  Eye,
  Layers,
  Rocket,
  Sliders,
  Sparkles,
  Square,
  Target,
  UploadCloud,
} from "lucide-react";
import { apiClient, extractApiError } from "../api/client";
import MetricCard from "../components/MetricCard";
import PlotlyChart from "../components/PlotlyChart";
import StatusBadge from "../components/StatusBadge";
import { PageStateGate } from "../components/StateBoundary";
import { useApp } from "../context/AppContext";
import { useLiveQuery } from "../hooks/useLiveQuery";

const ALGORITHMS = {
  classification: [
    "LogisticRegression",
    "RandomForestClassifier",
    "GradientBoostingClassifier",
  ],
  regression: [
    "LinearRegression",
    "RandomForestRegressor",
    "GradientBoostingRegressor",
  ],
};

const AUTOML_STAGES = [
  { key: "DATASET_VALIDATION", label: "1. Dataset validation" },
  { key: "DATA_PREPROCESSING", label: "2. Data preprocessing" },
  { key: "TRAINING_CANDIDATES", label: "3. Training candidates" },
  { key: "EVALUATING_MODELS", label: "4. Evaluating models" },
  { key: "COMPARING_RESULTS", label: "5. Comparing results" },
  { key: "SAVING_RECOMMENDED_MODEL", label: "6. Saving model" },
];

const ACTIVE_JOB_STORAGE_KEY = "modelguard_active_training_job_id";

export default function TrainingPage() {
  const { showToast } = useApp();
  const fileInputRef = useRef(null);

  const [studioMode, setStudioMode] = useState("quick_automl"); // quick_automl | advanced
  const [datasetId, setDatasetId] = useState("");
  const [selectedFile, setSelectedFile] = useState(null);
  const [uploadName, setUploadName] = useState("");
  const [uploadingCsv, setUploadingCsv] = useState(false);

  const [targetCol, setTargetCol] = useState("");
  const [taskType, setTaskType] = useState("classification");
  const [confirmingTarget, setConfirmingTarget] = useState(false);

  const [modelName, setModelName] = useState("ModelGuardAutoML");
  const [selectedAlgorithms, setSelectedAlgorithms] = useState(ALGORITHMS.classification);
  const [testSize, setTestSize] = useState(0.2);

  // Advanced options
  const [useCustomPrep, setUseCustomPrep] = useState(false);
  const [missingNumeric, setMissingNumeric] = useState("median");
  const [scalingStrategy, setScalingStrategy] = useState("standard");
  const [encodingStrategy, setEncodingStrategy] = useState("onehot");
  const [splitStrategy, setSplitStrategy] = useState("auto");
  const [nEstimators, setNEstimators] = useState(120);
  const [maxDepth, setMaxDepth] = useState("");
  const [learningRate, setLearningRate] = useState(0.1);
  const [logregC, setLogregC] = useState(1.0);
  const [maxIter, setMaxIter] = useState(1000);
  const [tuningMode, setTuningMode] = useState("default");
  const [cvFolds, setCvFolds] = useState(3);
  const [timeBudgetSeconds, setTimeBudgetSeconds] = useState(120);
  const [enableSampling, setEnableSampling] = useState(false);
  const [sampleSize, setSampleSize] = useState(1000);

  const [submitting, setSubmitting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [activeJob, setActiveJob] = useState(null);
  const [elapsedMs, setElapsedMs] = useState(0);
  const [inspectedVersion, setInspectedVersion] = useState(null);

  const { data, loading, error, reload } = useLiveQuery(async () => {
    const [dsResp, jobsResp, versionsResp] = await Promise.all([
      apiClient.get("/datasets"),
      apiClient.get("/training"),
      apiClient.get("/models/versions"),
    ]);
    return {
      datasets: dsResp.data || [],
      jobs: jobsResp.data || [],
      versions: versionsResp.data || [],
    };
  });

  const datasets = data?.datasets || [];
  const jobs = data?.jobs || [];
  const versions = data?.versions || [];
  const selectedDatasetId = datasetId || datasets[0]?.id || "";
  const activeDataset = datasets.find((d) => String(d.id) === String(selectedDatasetId));

  const { data: datasetDetail, reload: reloadDatasetDetail } = useLiveQuery(
    async () => {
      if (!selectedDatasetId) return null;
      const resp = await apiClient.get(`/datasets/${selectedDatasetId}`);
      return resp.data;
    },
    [selectedDatasetId]
  );

  // Sync target/task hints strictly without auto-confirming unset target
  useEffect(() => {
    if (!datasetDetail) return;
    if (datasetDetail.target_column) {
      setTargetCol(datasetDetail.target_column);
      setTaskType((datasetDetail.task_type || "classification").toLowerCase());
    } else {
      setTargetCol("");
      const rec = datasetDetail.quality_report?.target_recommendation;
      if (rec?.suggested_task_type) {
        setTaskType(rec.suggested_task_type);
      }
    }
  }, [datasetDetail?.id, datasetDetail?.target_column]);

  useEffect(() => {
    const valid = ALGORITHMS[taskType] || ALGORITHMS.classification;
    setSelectedAlgorithms(valid);
  }, [taskType]);

  // Restore active or most recent job across refreshes
  useEffect(() => {
    if (!jobs.length) return;
    const savedId = localStorage.getItem(ACTIVE_JOB_STORAGE_KEY);
    const inFlight = jobs.find((j) => j.status === "QUEUED" || j.status === "RUNNING");
    if (inFlight) {
      setActiveJob(inFlight);
      localStorage.setItem(ACTIVE_JOB_STORAGE_KEY, String(inFlight.id));
    } else if (!activeJob && savedId) {
      const matched = jobs.find((j) => String(j.id) === String(savedId));
      if (matched) setActiveJob(matched);
    } else if (!activeJob) {
      setActiveJob(jobs[0]);
    }
  }, [jobs]);

  // Poll backend while active job is RUNNING or QUEUED & tick live elapsed clock
  useEffect(() => {
    if (!activeJob || (activeJob.status !== "QUEUED" && activeJob.status !== "RUNNING")) {
      return undefined;
    }
    const pollTimer = setInterval(async () => {
      try {
        const resp = await apiClient.get(`/training/${activeJob.id}`);
        const updated = resp.data;
        setActiveJob(updated);
        if (updated.status === "COMPLETED" || updated.status === "FAILED" || updated.status === "CANCELLED") {
          localStorage.removeItem(ACTIVE_JOB_STORAGE_KEY);
          reload();
          if (updated.status === "COMPLETED") {
            showToast(`AutoML Job #${updated.id} completed (${updated.current_algorithm || updated.algorithm}).`, "success");
          } else if (updated.status === "CANCELLED") {
            showToast(`Training Job #${updated.id} cancelled.`, "info");
          } else {
            showToast(`Training Job #${updated.id} failed: ${updated.error_message || "error"}`, "warning");
          }
        }
      } catch {
        // Ignore transient poll errors
      }
    }, 650);

    const clockTimer = setInterval(() => {
      if (activeJob.created_at) {
        setElapsedMs(Math.max(0, Date.now() - new Date(activeJob.created_at).getTime()));
      }
    }, 250);

    return () => {
      clearInterval(pollTimer);
      clearInterval(clockTimer);
    };
  }, [activeJob?.id, activeJob?.status]);

  const handleCsvUpload = async (file) => {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".csv")) {
      showToast("Only CSV (.csv) datasets are supported.", "warning");
      return;
    }
    setUploadingCsv(true);
    try {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("name", (uploadName || file.name.replace(/\.csv$/i, "")).trim());
      const resp = await apiClient.post("/datasets/upload", formData);
      setDatasetId(String(resp.data.id));
      setSelectedFile(null);
      setUploadName("");
      await reload();
      showToast(
        `Uploaded "${resp.data.name}" (${resp.data.row_count} rows). Confirm target column next.`,
        "success"
      );
    } catch (err) {
      showToast(extractApiError(err, "Dataset upload failed."), "warning");
    } finally {
      setUploadingCsv(false);
    }
  };

  const handleConfirmTarget = async (colToConfirm, taskOverride) => {
    if (!selectedDatasetId || !colToConfirm) {
      showToast("Choose a target column to confirm.", "warning");
      return;
    }
    setConfirmingTarget(true);
    try {
      const resp = await apiClient.post(`/datasets/${selectedDatasetId}/target`, {
        target_column: colToConfirm,
        task_type: taskOverride || taskType || null,
      });
      setTargetCol(resp.data.dataset.target_column);
      setTaskType(resp.data.dataset.task_type);
      await reload();
      await reloadDatasetDetail();
      showToast(
        `Confirmed target "${resp.data.dataset.target_column}" (${resp.data.dataset.task_type}).`,
        "success"
      );
    } catch (err) {
      showToast(extractApiError(err, "Target confirmation failed."), "warning");
    } finally {
      setConfirmingTarget(false);
    }
  };

  const toggleAlgo = (algo) => {
    setSelectedAlgorithms((prev) =>
      prev.includes(algo) ? prev.filter((a) => a !== algo) : [...prev, algo]
    );
  };

  const buildAlgoParams = (algoName) => {
    if (algoName === "LinearRegression") return {};
    if (algoName === "LogisticRegression") {
      return { C: Number(logregC) || 1.0, max_iter: Number(maxIter) || 1000 };
    }
    const base = { n_estimators: Number(nEstimators) || 120 };
    if (maxDepth !== "" && Number(maxDepth) > 0) base.max_depth = Number(maxDepth);
    if (algoName.includes("GradientBoosting")) base.learning_rate = Number(learningRate) || 0.1;
    return base;
  };

  const handleStartAutoML = async (e) => {
    e.preventDefault();
    if (!selectedDatasetId) {
      showToast("Upload or select a CSV dataset first.", "warning");
      return;
    }
    const effectiveTarget = targetCol || datasetDetail?.target_column;
    if (!effectiveTarget) {
      showToast("Select and confirm a target column before starting training.", "warning");
      return;
    }
    if (studioMode === "advanced" && selectedAlgorithms.length < 1) {
      showToast("Select at least 1 algorithm in Advanced mode.", "warning");
      return;
    }

    setSubmitting(true);
    try {
      const algosToRun =
        studioMode === "quick_automl"
          ? ALGORITHMS[taskType] || ALGORITHMS.classification
          : selectedAlgorithms;

      const hpMap = {};
      if (studioMode === "advanced") {
        algosToRun.forEach((algo) => {
          hpMap[algo] = buildAlgoParams(algo);
        });
      }

      const payload = {
        dataset_id: Number(selectedDatasetId),
        model_name: modelName.trim() || "ModelGuardAutoML",
        target_column: effectiveTarget,
        task_type: taskType,
        mode: studioMode,
        algorithms: algosToRun,
        test_size: Number(testSize),
        hyperparameters_by_algorithm: hpMap,
        preprocessing_config:
          studioMode === "advanced" && useCustomPrep
            ? {
                missing_numeric_strategy: missingNumeric,
                scaling_strategy: scalingStrategy,
                encoding_strategy: encodingStrategy,
                split_strategy: splitStrategy,
                train_ratio: Number((1.0 - Number(testSize) - 0.15).toFixed(2)),
                val_ratio: Number(testSize),
                test_ratio: 0.15,
              }
            : null,
        time_budget_seconds: studioMode === "quick_automl" ? 120 : Number(timeBudgetSeconds) || 120,
        cv_folds: studioMode === "quick_automl" ? 3 : Number(cvFolds) || 0,
        tuning_mode: studioMode === "quick_automl" ? "default" : tuningMode,
        sample_size: studioMode === "advanced" && enableSampling ? Number(sampleSize) : null,
        run_sync: false,
      };

      const startResp = await apiClient.post("/training/automl", payload);
      setActiveJob(startResp.data);
      setInspectedVersion(null);
      localStorage.setItem(ACTIVE_JOB_STORAGE_KEY, String(startResp.data.id));
      showToast(`Started ${studioMode === "quick_automl" ? "Quick AutoML" : "Advanced"} Job #${startResp.data.id}.`, "info");
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Unable to start training job."), "warning");
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancelJob = async (jobId) => {
    setCancelling(true);
    try {
      const resp = await apiClient.post(`/training/${jobId}/cancel`);
      setActiveJob(resp.data);
      showToast(`Cancellation requested for Job #${jobId}.`, "info");
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Cancellation failed."), "warning");
    } finally {
      setCancelling(false);
    }
  };

  const handleDeployVersion = async (versionId) => {
    try {
      await apiClient.post("/deployments/deploy", {
        model_version_id: versionId,
        notes: "Manually deployed from AutoML Studio",
      });
      showToast(`Model version #${versionId} deployed to production.`, "success");
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Deployment failed."), "warning");
    }
  };

  const targetRec = datasetDetail?.quality_report?.target_recommendation;
  const candidateIds = activeJob?.result_summary?.candidate_ids || [];
  const candidateVersions = candidateIds
    .map((id) => versions.find((v) => v.id === id))
    .filter(Boolean);
  const recommendedVersion =
    candidateVersions.find((v) => v.id === activeJob?.result_summary?.best_version_id) ||
    candidateVersions[0] ||
    (activeJob?.model_version_id ? versions.find((v) => v.id === activeJob.model_version_id) : null);

  const displayedVersion = inspectedVersion || recommendedVersion || versions[0] || null;
  const metricsObj = displayedVersion?.metrics || {};
  const cm = metricsObj.confusion_matrix;
  const featureImportance = displayedVersion?.feature_importance || [];
  const isJobRunning = activeJob && (activeJob.status === "QUEUED" || activeJob.status === "RUNNING");

  const activeStageIdx = AUTOML_STAGES.findIndex((s) => s.key === activeJob?.stage);

  return (
    <PageStateGate
      sectionName="Model Training Studio (AutoML)"
      liveLoading={loading}
      liveError={error}
      onRetryLive={reload}
      emptyTitle="No training jobs yet"
      emptyDescription="Use Quick Train (AutoML) or Advanced Training below to build and compare Scikit-learn models."
    >
      {/* Top Mode Switcher */}
      <section className="card">
        <div className="card-header" style={{ marginBottom: 4 }}>
          <div>
            <h2 className="card-title">ModelGuard AutoML Studio</h2>
            <p className="card-subtitle">
              Leakage-free Scikit-learn training, automatic validation comparison, and unified Model Registry registration
            </p>
          </div>
          <div className="tab-bar">
            <button
              type="button"
              className={`tab-btn ${studioMode === "quick_automl" ? "active" : ""}`}
              onClick={() => setStudioMode("quick_automl")}
            >
              <Sparkles size={13} /> Quick Train (AutoML)
            </button>
            <button
              type="button"
              className={`tab-btn ${studioMode === "advanced" ? "active" : ""}`}
              onClick={() => setStudioMode("advanced")}
            >
              <Sliders size={13} /> Advanced Training
            </button>
          </div>
        </div>
      </section>

      <div className="grid-asymmetric" style={{ alignItems: "start" }}>
        {/* Left Column: Dataset + Target Confirmation + Quick/Advanced Form */}
        <form className="card" onSubmit={handleStartAutoML} style={{ display: "grid", gap: 16 }}>
          {/* Step 1: CSV Upload or Dataset Pick */}
          <div className="panel-elevated" style={{ display: "grid", gap: 10 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
              <strong>1. Dataset Selection &amp; Intelligent Analysis</strong>
              <Database size={15} style={{ color: "var(--accent)" }} />
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr auto", gap: 8, alignItems: "center" }}>
              <select
                className="select"
                value={selectedDatasetId}
                onChange={(e) => setDatasetId(e.target.value)}
                aria-label="Choose dataset for training"
              >
                {datasets.length === 0 ? (
                  <option value="">No datasets uploaded yet — upload a CSV below</option>
                ) : (
                  datasets.map((ds) => (
                    <option key={ds.id} value={ds.id}>
                      #{ds.id} {ds.name} ({ds.row_count} rows · {ds.target_column || "Confirm target"})
                    </option>
                  ))
                )}
              </select>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => fileInputRef.current?.click()}
                disabled={uploadingCsv}
              >
                <UploadCloud size={13} /> {uploadingCsv ? "Uploading..." : "Upload CSV"}
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept=".csv"
                style={{ display: "none" }}
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  setSelectedFile(f || null);
                  if (f) handleCsvUpload(f);
                }}
              />
            </div>

            {datasetDetail && (
              <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0, 1fr))", gap: 8, fontSize: 12 }}>
                <div className="sub-surface">
                  <div className="kpi-label">Size</div>
                  <div className="mono" style={{ fontWeight: 700 }}>
                    {datasetDetail.row_count} × {datasetDetail.columns?.length || datasetDetail.feature_count + 1}
                  </div>
                </div>
                <div className="sub-surface">
                  <div className="kpi-label">Numeric / Cat</div>
                  <div className="mono" style={{ fontWeight: 700 }}>
                    {datasetDetail.quality_report?.numeric_columns?.length ?? 0} /{" "}
                    {datasetDetail.quality_report?.categorical_columns?.length ?? 0}
                  </div>
                </div>
                <div className="sub-surface">
                  <div className="kpi-label">Missing Cells</div>
                  <div className="mono" style={{ fontWeight: 700 }}>
                    {datasetDetail.quality_report?.total_missing ?? 0}
                  </div>
                </div>
                <div className="sub-surface">
                  <div className="kpi-label">Duplicates</div>
                  <div className="mono" style={{ fontWeight: 700 }}>
                    {datasetDetail.duplicate_count ?? 0}
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Step 2 & 3: Explicit Target Confirmation & Problem Type */}
          <div className="panel-elevated" style={{ display: "grid", gap: 10 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <strong>2. Confirm Target Column &amp; Task Type</strong>
              <Target size={15} style={{ color: "var(--accent)" }} />
            </div>

            {targetRec?.suggested_column && !datasetDetail?.target_column && (
              <div className="banner" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
                <div style={{ fontSize: 12.5 }}>
                  <strong>Suggestion:</strong> {targetRec.reason}
                </div>
                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  disabled={confirmingTarget}
                  onClick={() => handleConfirmTarget(targetRec.suggested_column, targetRec.suggested_task_type)}
                >
                  Confirm Suggested Target ({targetRec.suggested_column})
                </button>
              </div>
            )}

            <div className="grid-3" style={{ gap: 10 }}>
              <div>
                <label className="field-label" htmlFor="automl-target">Target Column</label>
                <div style={{ display: "flex", gap: 6 }}>
                  <select
                    id="automl-target"
                    className="select"
                    value={targetCol}
                    onChange={(e) => setTargetCol(e.target.value)}
                  >
                    <option value="">-- Select target --</option>
                    {(datasetDetail?.columns || []).map((c) => (
                      <option key={c.column_name} value={c.column_name}>
                        {c.column_name} ({c.dtype})
                      </option>
                    ))}
                  </select>
                  {targetCol && targetCol !== datasetDetail?.target_column && (
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={confirmingTarget}
                      onClick={() => handleConfirmTarget(targetCol, taskType)}
                    >
                      Confirm
                    </button>
                  )}
                </div>
              </div>

              <div>
                <label className="field-label" htmlFor="automl-task">3. Problem Type</label>
                <select
                  id="automl-task"
                  className="select"
                  value={taskType}
                  onChange={(e) => setTaskType(e.target.value)}
                >
                  <option value="classification">Classification</option>
                  <option value="regression">Regression</option>
                </select>
              </div>

              <div>
                <label className="field-label" htmlFor="automl-name">Model Name</label>
                <input
                  id="automl-name"
                  className="input"
                  value={modelName}
                  onChange={(e) => setModelName(e.target.value)}
                  required
                />
              </div>
            </div>
          </div>

          {/* Mode-Specific Controls */}
          {studioMode === "quick_automl" ? (
            <div className="sub-surface" style={{ fontSize: 12.5 }}>
              <strong>Quick Train AutoML Suite ({taskType}):</strong> Trains &amp; compares{" "}
              <span className="mono">{(ALGORITHMS[taskType] || []).join(", ")}</span> using leakage-free Scikit-learn pipelines,
              3-fold cross-validation, automatic stratified/time-based splits, and validation-metric ranking.
            </div>
          ) : (
            <div className="panel-elevated" style={{ display: "grid", gap: 12 }}>
              <strong>Advanced Training Configuration</strong>

              <div>
                <span className="field-label">Candidate Algorithms ({taskType})</span>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
                  {(ALGORITHMS[taskType] || []).map((algo) => (
                    <label
                      key={algo}
                      className="sub-surface"
                      style={{ display: "inline-flex", alignItems: "center", gap: 6, padding: "6px 10px", fontSize: 12, cursor: "pointer" }}
                    >
                      <input
                        type="checkbox"
                        checked={selectedAlgorithms.includes(algo)}
                        onChange={() => toggleAlgo(algo)}
                      />
                      <span className="mono">{algo}</span>
                    </label>
                  ))}
                </div>
              </div>

              <div className="grid-3" style={{ gap: 10 }}>
                <div>
                  <label className="field-label">Validation Ratio</label>
                  <input className="input" type="number" min="0.1" max="0.45" step="0.05" value={testSize} onChange={(e) => setTestSize(e.target.value)} />
                </div>
                <div>
                  <label className="field-label">Time Budget (sec)</label>
                  <input className="input" type="number" min="5" max="1800" value={timeBudgetSeconds} onChange={(e) => setTimeBudgetSeconds(e.target.value)} />
                </div>
                <div>
                  <label className="field-label">CV Folds (0 = Off)</label>
                  <input className="input" type="number" min="0" max="10" value={cvFolds} onChange={(e) => setCvFolds(e.target.value)} />
                </div>
                <div>
                  <label className="field-label">Tuning Strategy</label>
                  <select className="select" value={tuningMode} onChange={(e) => setTuningMode(e.target.value)}>
                    <option value="default">Configured Parameters</option>
                    <option value="randomized">RandomizedSearchCV</option>
                  </select>
                </div>
                <div>
                  <label className="field-label">Tree n_estimators</label>
                  <input className="input" type="number" min="20" max="500" step="10" value={nEstimators} onChange={(e) => setNEstimators(e.target.value)} />
                </div>
                <div>
                  <label className="field-label">Max Depth (opt)</label>
                  <input className="input" type="number" min="1" max="40" placeholder="Auto" value={maxDepth} onChange={(e) => setMaxDepth(e.target.value)} />
                </div>
                <div>
                  <label className="field-label">GB Learning Rate</label>
                  <input className="input" type="number" min="0.01" max="1.0" step="any" value={learningRate} onChange={(e) => setLearningRate(e.target.value)} />
                </div>
                <div>
                  <label className="field-label">LogReg C / max_iter</label>
                  <div style={{ display: "flex", gap: 6 }}>
                    <input className="input" type="number" min="0.01" max="100" step="any" value={logregC} onChange={(e) => setLogregC(e.target.value)} />
                    <input className="input" type="number" min="100" max="5000" step="100" value={maxIter} onChange={(e) => setMaxIter(e.target.value)} />
                  </div>
                </div>
                <div>
                  <label className="field-label">Optional Sampling</label>
                  <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                    <input type="checkbox" checked={enableSampling} onChange={(e) => setEnableSampling(e.target.checked)} />
                    <input className="input" type="number" min="30" max="200000" disabled={!enableSampling} value={sampleSize} onChange={(e) => setSampleSize(e.target.value)} />
                  </div>
                </div>
              </div>

              <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 12.5 }}>
                <input type="checkbox" checked={useCustomPrep} onChange={(e) => setUseCustomPrep(e.target.checked)} />
                <span>Override dataset preprocessing options</span>
              </label>

              {useCustomPrep && (
                <div className="grid-4" style={{ gap: 8 }}>
                  <select className="select" value={missingNumeric} onChange={(e) => setMissingNumeric(e.target.value)}>
                    <option value="median">Num: Median</option>
                    <option value="mean">Num: Mean</option>
                    <option value="constant_zero">Num: Zero</option>
                  </select>
                  <select className="select" value={scalingStrategy} onChange={(e) => setScalingStrategy(e.target.value)}>
                    <option value="standard">StandardScaler</option>
                    <option value="minmax">MinMaxScaler</option>
                    <option value="robust">RobustScaler</option>
                    <option value="none">No Scaling</option>
                  </select>
                  <select className="select" value={encodingStrategy} onChange={(e) => setEncodingStrategy(e.target.value)}>
                    <option value="onehot">OneHotEncoder</option>
                    <option value="ordinal">OrdinalEncoder</option>
                  </select>
                  <select className="select" value={splitStrategy} onChange={(e) => setSplitStrategy(e.target.value)}>
                    <option value="auto">Auto Split</option>
                    <option value="stratified">Stratified</option>
                    <option value="time_based">Time-Based</option>
                  </select>
                </div>
              )}
            </div>
          )}

          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
            <span style={{ fontSize: 12, color: "var(--text-muted)" }}>
              {targetCol
                ? `Target confirmed: "${targetCol}" (${taskType})`
                : "Confirm target column above to unlock training."}
            </span>
            <button type="submit" className="btn btn-primary" disabled={submitting || !targetCol || isJobRunning}>
              <Cpu size={14} />
              <span>
                {submitting
                  ? "Starting Job..."
                  : isJobRunning
                    ? "Job Running..."
                    : studioMode === "quick_automl"
                      ? "4. Start Auto Training"
                      : "Start Advanced Training"}
              </span>
            </button>
          </div>
        </form>

        {/* Right Column: Live 6-Stage Progress Interface & Persistent Job Queue */}
        <div style={{ display: "grid", gap: 16, minWidth: 0 }}>
          {activeJob && (
            <div className="card" style={{ display: "grid", gap: 12 }}>
              <div className="card-header" style={{ marginBottom: 2 }}>
                <div>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <h2 className="card-title">Live Training Execution · Job #{activeJob.id}</h2>
                    <StatusBadge label={activeJob.status} />
                    <StatusBadge label={activeJob.stage} />
                  </div>
                  <p className="card-subtitle">
                    Mode: <span className="mono">{activeJob.mode}</span> · Current Algorithm:{" "}
                    <strong className="mono">{activeJob.current_algorithm || activeJob.algorithm}</strong> · Elapsed:{" "}
                    <strong className="mono">
                      {isJobRunning
                        ? `${(elapsedMs / 1000).toFixed(1)} s`
                        : `${(Number(activeJob.duration_ms || 0) / 1000).toFixed(2)} s`}
                    </strong>
                  </p>
                </div>
                {isJobRunning && (
                  <button
                    type="button"
                    className="btn btn-danger btn-sm"
                    disabled={cancelling}
                    onClick={() => handleCancelJob(activeJob.id)}
                  >
                    <Square size={12} /> {cancelling ? "Cancelling..." : "Cancel Job"}
                  </button>
                )}
              </div>

              {/* Real 6-Stage AutoML Stepper (No Fake Percentages) */}
              <div className="stepper">
                {AUTOML_STAGES.map((st, idx) => {
                  const isDone =
                    activeJob.status === "COMPLETED" ||
                    (activeStageIdx > idx && activeJob.status !== "FAILED");
                  const isCurrent =
                    activeJob.status === "RUNNING" && activeJob.stage === st.key;
                  return (
                    <div
                      key={st.key}
                      className={`step-pill ${isDone ? "done" : isCurrent ? "current" : ""}`}
                    >
                      <span className="step-dot">{isDone ? <Check size={11} /> : idx + 1}</span>
                      <span>{st.label}</span>
                    </div>
                  );
                })}
              </div>

              {activeJob.error_message && (
                <div className="banner banner-danger" style={{ fontSize: 12.5 }}>
                  <strong>Job Error:</strong> {activeJob.error_message}
                </div>
              )}

              {(activeJob.logs || []).length > 0 && (
                <div
                  className="mono"
                  style={{
                    fontSize: 11,
                    lineHeight: 1.55,
                    maxHeight: 155,
                    overflowY: "auto",
                    background: "var(--surface-muted)",
                    padding: 10,
                    borderRadius: 8,
                  }}
                >
                  {activeJob.logs.map((line, i) => (
                    <div key={i}>{line}</div>
                  ))}
                </div>
              )}
            </div>
          )}

          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Persistent Training History</h2>
                <p className="card-subtitle">Preserved across page refreshes (click any row to inspect leaderboard &amp; logs)</p>
              </div>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Job</th>
                    <th>Mode</th>
                    <th>Status / Stage</th>
                    <th>Duration</th>
                    <th>Winner</th>
                  </tr>
                </thead>
                <tbody>
                  {jobs.slice(0, 10).map((job) => (
                    <tr
                      key={job.id}
                      onClick={() => setActiveJob(job)}
                      style={{ cursor: "pointer" }}
                      className={activeJob?.id === job.id ? "selected-row" : ""}
                    >
                      <td className="mono">#{job.id}</td>
                      <td className="mono">{job.mode}</td>
                      <td>
                        <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                          <StatusBadge label={job.status} />
                          {job.stage !== job.status && <StatusBadge label={job.stage} />}
                        </div>
                      </td>
                      <td className="mono">
                        {job.duration_ms ? `${Number(job.duration_ms).toFixed(0)} ms` : "-"}
                      </td>
                      <td className="mono">{job.current_algorithm || job.algorithm}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>

      {/* AutoML Candidate Comparison Leaderboard & Recommended Model */}
      {candidateVersions.length > 0 && (
        <div className="card">
          <div className="card-header">
            <div>
              <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                <span className="badge badge-success">
                  <Award size={12} /> Recommended Model
                </span>
                <StatusBadge label={`Selection Metric: ${activeJob?.result_summary?.selection_metric}`} tone="badge-info" />
                {activeJob?.result_summary?.sampling?.sampling_applied && (
                  <StatusBadge
                    label={`Sampled ${activeJob.result_summary.sampling.used_rows}/${activeJob.result_summary.sampling.original_rows} rows`}
                    tone="badge-warning"
                  />
                )}
              </div>
              <h2 className="card-title" style={{ marginTop: 6 }}>
                Model Comparison Leaderboard (AutoML Job #{activeJob?.id})
              </h2>
              <p className="card-subtitle">
                {activeJob?.result_summary?.recommended_reason}
              </p>
            </div>
            {recommendedVersion && (
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setInspectedVersion(recommendedVersion)}
                >
                  <Eye size={13} /> View Results
                </button>
                <Link to="/registry" className="btn btn-sm">
                  <Layers size={13} /> View Model Details
                </Link>
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={() => handleDeployVersion(recommendedVersion.id)}
                >
                  <Rocket size={13} /> Deploy Model
                </button>
              </div>
            )}
          </div>

          <div className="grid-asymmetric">
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Rank</th>
                    <th>Algorithm</th>
                    <th>Version</th>
                    <th>Val Score</th>
                    <th>CV Score</th>
                    <th>Train Metric</th>
                    <th>Duration</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {candidateVersions.map((cand, idx) => (
                    <tr
                      key={cand.id}
                      className={displayedVersion?.id === cand.id ? "selected-row" : ""}
                    >
                      <td>
                        {idx === 0 ? (
                          <span className="badge badge-success">
                            <Award size={12} /> Recommended
                          </span>
                        ) : (
                          `#${idx + 1}`
                        )}
                      </td>
                      <td className="mono" style={{ fontWeight: 600 }}>{cand.algorithm}</td>
                      <td className="mono">{cand.version_tag}</td>
                      <td className="mono" style={{ fontWeight: 700 }}>
                        {cand.primary_metric_value !== null && cand.primary_metric_value !== undefined
                          ? Number(cand.primary_metric_value).toFixed(4)
                          : "N/A"}
                      </td>
                      <td className="mono">
                        {cand.metrics?.cv_score_mean !== undefined
                          ? Number(cand.metrics.cv_score_mean).toFixed(4)
                          : "-"}
                      </td>
                      <td className="mono">
                        {cand.metrics?.train_primary_metric !== undefined
                          ? Number(cand.metrics.train_primary_metric).toFixed(4)
                          : "-"}
                      </td>
                      <td className="mono">{cand.training_duration_ms.toFixed(1)} ms</td>
                      <td>
                        <div style={{ display: "flex", gap: 6 }}>
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => setInspectedVersion(cand)}
                          >
                            Results
                          </button>
                          <button
                            type="button"
                            className="btn btn-primary btn-sm"
                            onClick={() => handleDeployVersion(cand.id)}
                          >
                            Deploy
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <PlotlyChart
              data={[
                {
                  x: candidateVersions.map((c) => c.algorithm),
                  y: candidateVersions.map((c) => c.primary_metric_value ?? 0),
                  type: "bar",
                  marker: {
                    color: candidateVersions.map((_, idx) =>
                      idx === 0 ? "#10b981" : "#3b82f6"
                    ),
                  },
                },
              ]}
              layout={{
                yaxis: { title: activeJob?.result_summary?.selection_metric || "Score" },
                showlegend: false,
              }}
              height={240}
            />
          </div>
        </div>
      )}

      {/* Detailed Evaluation Results (Confusion Matrix, ROC-AUC, Feature Importance) */}
      {displayedVersion && (
        <>
          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">
                  Model Evaluation Results: {displayedVersion.algorithm} (
                  <span className="mono">{displayedVersion.version_tag}</span>)
                </h2>
                <p className="card-subtitle">
                  Target: <code>{displayedVersion.target_column}</code> · Task:{" "}
                  <code>{displayedVersion.task_type}</code> · Duration:{" "}
                  <span className="mono">
                    {displayedVersion.training_duration_ms?.toFixed(1)} ms
                  </span>
                </p>
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                <Link to="/registry" className="btn btn-sm">
                  View Model Details <ArrowRight size={13} />
                </Link>
                {!["Deployed", "Monitoring", "Drift detected", "Retraining"].includes(
                  displayedVersion.status
                ) && (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={() => handleDeployVersion(displayedVersion.id)}
                  >
                    <Rocket size={13} /> Deploy Model
                  </button>
                )}
              </div>
            </div>

            {displayedVersion.task_type === "classification" ? (
              <div className="grid-kpi">
                <MetricCard label="Accuracy" value={(metricsObj.accuracy ?? 0).toFixed(4)} />
                <MetricCard label="Precision" value={(metricsObj.precision ?? 0).toFixed(4)} />
                <MetricCard label="Recall" value={(metricsObj.recall ?? 0).toFixed(4)} />
                <MetricCard label="F1 Score" value={(metricsObj.f1_score ?? 0).toFixed(4)} tone="success" />
                {metricsObj.roc_auc !== undefined && (
                  <MetricCard label="ROC-AUC" value={metricsObj.roc_auc.toFixed(4)} tone="info" />
                )}
              </div>
            ) : (
              <div className="grid-kpi">
                <MetricCard label="MAE" value={(metricsObj.mae ?? 0).toFixed(4)} />
                <MetricCard label="MSE" value={(metricsObj.mse ?? 0).toFixed(4)} />
                <MetricCard label="RMSE" value={(metricsObj.rmse ?? 0).toFixed(4)} tone="warning" />
                <MetricCard label="R² Score" value={(metricsObj.r2_score ?? 0).toFixed(4)} tone="success" />
              </div>
            )}
          </div>

          <div className="grid-2">
            {cm && (
              <div className="card">
                <div className="card-header">
                  <div>
                    <h2 className="card-title">Validation Confusion Matrix</h2>
                    <p className="card-subtitle">Actual vs Predicted counts</p>
                  </div>
                </div>
                <PlotlyChart
                  data={[
                    {
                      z: cm,
                      x: cm[0]?.map((_, idx) => `Pred ${idx}`) || [],
                      y: cm.map((_, idx) => `Actual ${idx}`),
                      type: "heatmap",
                      colorscale: "Blues",
                    },
                  ]}
                  layout={{ margin: { l: 80, r: 20, t: 20, b: 48 } }}
                  height={265}
                />
              </div>
            )}

            {featureImportance.length > 0 && (
              <div className="card">
                <div className="card-header">
                  <div>
                    <h2 className="card-title">Feature Importance</h2>
                    <p className="card-subtitle">Normalized contribution weights</p>
                  </div>
                </div>
                <PlotlyChart
                  data={[
                    {
                      x: featureImportance.slice(0, 12).map((f) => f.importance),
                      y: featureImportance.slice(0, 12).map((f) => f.feature),
                      type: "bar",
                      orientation: "h",
                      marker: { color: "#7c3aed" },
                    },
                  ]}
                  layout={{
                    margin: { l: 130, r: 20, t: 16, b: 36 },
                    yaxis: { autorange: "reversed" },
                    xaxis: { title: "Relative Importance" },
                    showlegend: false,
                  }}
                  height={265}
                />
              </div>
            )}
          </div>
        </>
      )}
    </PageStateGate>
  );
}
