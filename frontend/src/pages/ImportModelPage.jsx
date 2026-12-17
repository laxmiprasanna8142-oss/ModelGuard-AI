import React, { useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowRight,
  CheckCircle2,
  FileCode2,
  Rocket,
  ShieldCheck,
  UploadCloud,
} from "lucide-react";
import { apiClient, extractApiError } from "../api/client";
import MetricCard from "../components/MetricCard";
import StatusBadge from "../components/StatusBadge";
import { EmptyState, PageStateGate } from "../components/StateBoundary";
import { useApp } from "../context/AppContext";
import { useLiveQuery } from "../hooks/useLiveQuery";

const SAMPLE_JSON_DEFAULT = JSON.stringify(
  {
    credit_score: 690,
    utilization: 0.35,
  },
  null,
  2
);

export default function ImportModelPage() {
  const { showToast } = useApp();
  const fileInputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  const [file, setFile] = useState(null);
  const [modelName, setModelName] = useState("");
  const [description, setDescription] = useState("");
  const [algorithm, setAlgorithm] = useState("RandomForestClassifier");
  const [taskType, setTaskType] = useState("classification");
  const [versionLabel, setVersionLabel] = useState("v1-external");
  const [expectedFeatures, setExpectedFeatures] = useState("credit_score, utilization");
  const [numericFeatures, setNumericFeatures] = useState("credit_score, utilization");
  const [categoricalFeatures, setCategoricalFeatures] = useState("");
  const [targetColumn, setTargetColumn] = useState("approved");
  const [datasetId, setDatasetId] = useState("");
  const [datasetName, setDatasetName] = useState("");
  const [metricsJson, setMetricsJson] = useState("");
  const [frameworkVersion, setFrameworkVersion] = useState("");
  const [dependencyVersionsJson, setDependencyVersionsJson] = useState("");
  const [expectedChecksum, setExpectedChecksum] = useState("");
  const [sampleInputJson, setSampleInputJson] = useState(SAMPLE_JSON_DEFAULT);

  const [submitting, setSubmitting] = useState(false);
  const [validationError, setValidationError] = useState("");
  const [importedResult, setImportedResult] = useState(null);

  const { data, loading, error, reload } = useLiveQuery(async () => {
    const [versionsResp, datasetsResp, modelsResp] = await Promise.all([
      apiClient.get("/models/versions?origin=IMPORTED"),
      apiClient.get("/datasets").catch(() => ({ data: [] })),
      apiClient.get("/models").catch(() => ({ data: [] })),
    ]);
    return {
      importedVersions: versionsResp.data || [],
      datasets: datasetsResp.data || [],
      models: modelsResp.data || [],
    };
  });

  const importedVersions = data?.importedVersions || [];
  const datasets = data?.datasets || [];
  const modelMap = Object.fromEntries((data?.models || []).map((m) => [m.id, m]));

  const acceptFile = (picked) => {
    if (!picked) return;
    const lower = picked.name.toLowerCase();
    if (lower.endsWith(".onnx")) {
      showToast(
        "ONNX is planned as a future extension. Upload a trusted Scikit-learn .joblib pipeline.",
        "warning"
      );
      return;
    }
    if (!lower.endsWith(".joblib")) {
      showToast("Only trusted Scikit-learn .joblib pipeline artifacts are supported.", "warning");
      return;
    }
    setFile(picked);
    if (!modelName) {
      setModelName(picked.name.replace(/\.joblib$/i, ""));
    }
  };

  const handleImportSubmit = async (e) => {
    e.preventDefault();
    setValidationError("");
    if (!file) {
      setValidationError("Select a trusted .joblib Scikit-learn pipeline file first.");
      return;
    }
    if (!modelName.trim()) {
      setValidationError("Model name is required.");
      return;
    }
    if (!expectedFeatures.trim()) {
      setValidationError("Expected input feature names are required.");
      return;
    }

    setSubmitting(true);
    try {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("model_name", modelName.trim());
      formData.append("algorithm", algorithm.trim());
      formData.append("task_type", taskType);
      formData.append("expected_features", expectedFeatures.trim());
      formData.append("sample_input_json", sampleInputJson.trim());
      if (description.trim()) formData.append("description", description.trim());
      if (numericFeatures.trim()) formData.append("numeric_features", numericFeatures.trim());
      if (categoricalFeatures.trim()) formData.append("categorical_features", categoricalFeatures.trim());
      if (targetColumn.trim()) formData.append("target_column", targetColumn.trim());
      if (datasetId) formData.append("dataset_id", String(datasetId));
      if (datasetName.trim()) formData.append("dataset_name", datasetName.trim());
      if (metricsJson.trim()) formData.append("metrics_json", metricsJson.trim());
      if (versionLabel.trim()) formData.append("model_version_label", versionLabel.trim());
      if (frameworkVersion.trim()) formData.append("framework_version", frameworkVersion.trim());
      if (dependencyVersionsJson.trim()) {
        formData.append("dependency_versions_json", dependencyVersionsJson.trim());
      }
      if (expectedChecksum.trim()) formData.append("expected_checksum", expectedChecksum.trim());

      const resp = await apiClient.post("/models/import", formData);
      setImportedResult(resp.data);
      showToast(
        `Validated & registered imported model ${resp.data.version_tag} cleanly.`,
        "success"
      );
      setFile(null);
      reload();
    } catch (err) {
      const msg = extractApiError(err, "Model validation or import failed.");
      setValidationError(msg);
      showToast(msg, "warning");
    } finally {
      setSubmitting(false);
    }
  };

  const handleDeployImported = async (versionId) => {
    try {
      await apiClient.post("/deployments/deploy", {
        model_version_id: versionId,
        notes: "Deployed from Import Existing Model",
      });
      showToast(`Imported model version #${versionId} deployed to production.`, "success");
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Deployment failed."), "warning");
    }
  };

  return (
    <PageStateGate
      sectionName="Import Existing Model"
      liveLoading={loading}
      liveError={error}
      onRetryLive={reload}
    >
      <div className="grid-kpi">
        <MetricCard
          label="Imported Versions"
          value={importedVersions.length}
          footnote="Unified with Model Registry"
          icon={FileCode2}
          tone="accent"
        />
        <MetricCard
          label="Supported Format"
          value=".joblib"
          footnote="ONNX planned as future extension"
          icon={ShieldCheck}
          tone="info"
        />
        <MetricCard
          label="Deserialization Guard"
          value="Restricted"
          footnote="SafeJoblibUnpickler + SHA-256"
          tone="success"
        />
      </div>

      <div className="grid-2" style={{ alignItems: "start" }}>
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Import Pre-Trained Scikit-learn Pipeline</h2>
              <p className="card-subtitle">
                Every uploaded artifact undergoes SafeJoblibUnpickler inspection, preprocessing verification, schema validation, and a live test prediction before registration.
              </p>
            </div>
          </div>

          <form onSubmit={handleImportSubmit} style={{ display: "grid", gap: 14 }}>
            <div
              className={`dropzone ${dragging ? "dragging" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                acceptFile(e.dataTransfer.files?.[0]);
              }}
              onClick={() => fileInputRef.current?.click()}
            >
              <UploadCloud size={28} style={{ color: "var(--accent)", marginBottom: 8 }} />
              <div style={{ fontWeight: 600, fontSize: 14 }}>
                {file ? file.name : "Drop a trusted .joblib pipeline artifact here"}
              </div>
              <div className="card-subtitle" style={{ marginTop: 4 }}>
                {file
                  ? `${(file.size / 1024).toFixed(1)} KB — click to choose a different artifact`
                  : "Supports Scikit-learn fitted Pipeline bundles (.joblib). Arbitrary pickle code execution is blocked."}
              </div>
              <input
                ref={fileInputRef}
                type="file"
                accept=".joblib"
                style={{ display: "none" }}
                onChange={(e) => acceptFile(e.target.files?.[0])}
              />
            </div>

            <div className="grid-2" style={{ gap: 12 }}>
              <div>
                <label className="field-label">Model Name</label>
                <input
                  className="input"
                  value={modelName}
                  onChange={(e) => setModelName(e.target.value)}
                  placeholder="ExternalCreditScorer"
                  required
                />
              </div>
              <div>
                <label className="field-label">Task Type</label>
                <select
                  className="select"
                  value={taskType}
                  onChange={(e) => setTaskType(e.target.value)}
                >
                  <option value="classification">classification</option>
                  <option value="regression">regression</option>
                </select>
              </div>
            </div>

            <div className="grid-2" style={{ gap: 12 }}>
              <div>
                <label className="field-label">Algorithm</label>
                <input
                  className="input"
                  value={algorithm}
                  onChange={(e) => setAlgorithm(e.target.value)}
                  placeholder="RandomForestClassifier"
                  required
                />
              </div>
              <div>
                <label className="field-label">External Version Tag</label>
                <input
                  className="input"
                  value={versionLabel}
                  onChange={(e) => setVersionLabel(e.target.value)}
                  placeholder="v1-external"
                />
              </div>
            </div>

            <div>
              <label className="field-label">Description</label>
              <input
                className="input"
                value={description}
                onChange={(e) => setDescription(e.target.value)}
                placeholder="Pre-trained scikit-learn risk scorer trained externally"
              />
            </div>

            <div>
              <label className="field-label">Expected Input Features (comma-separated or JSON array)</label>
              <input
                className="input mono"
                value={expectedFeatures}
                onChange={(e) => setExpectedFeatures(e.target.value)}
                placeholder="credit_score, utilization, segment"
                required
              />
            </div>

            <div className="grid-2" style={{ gap: 12 }}>
              <div>
                <label className="field-label">Numeric Features (optional)</label>
                <input
                  className="input mono"
                  value={numericFeatures}
                  onChange={(e) => setNumericFeatures(e.target.value)}
                  placeholder="credit_score, utilization"
                />
              </div>
              <div>
                <label className="field-label">Categorical Features (optional)</label>
                <input
                  className="input mono"
                  value={categoricalFeatures}
                  onChange={(e) => setCategoricalFeatures(e.target.value)}
                  placeholder="segment"
                />
              </div>
            </div>

            <div className="grid-2" style={{ gap: 12 }}>
              <div>
                <label className="field-label">Target Column Name</label>
                <input
                  className="input mono"
                  value={targetColumn}
                  onChange={(e) => setTargetColumn(e.target.value)}
                  placeholder="approved"
                />
              </div>
              <div>
                <label className="field-label">Link Reference Dataset (optional)</label>
                <select
                  className="select"
                  value={datasetId}
                  onChange={(e) => setDatasetId(e.target.value)}
                >
                  <option value="">None (External training data)</option>
                  {datasets.map((d) => (
                    <option key={d.id} value={d.id}>
                      #{d.id} {d.name} ({d.row_count} rows)
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="grid-2" style={{ gap: 12 }}>
              <div>
                <label className="field-label">Training Dataset Reference Name (optional)</label>
                <input
                  className="input"
                  value={datasetName}
                  onChange={(e) => setDatasetName(e.target.value)}
                  placeholder="external_credit_2025_q4"
                />
              </div>
              <div>
                <label className="field-label">Declared scikit-learn Version (optional)</label>
                <input
                  className="input mono"
                  value={frameworkVersion}
                  onChange={(e) => setFrameworkVersion(e.target.value)}
                  placeholder="1.6.1"
                />
              </div>
            </div>

            <div className="grid-2" style={{ gap: 12 }}>
              <div>
                <label className="field-label">Expected SHA-256 Checksum (optional)</label>
                <input
                  className="input mono"
                  value={expectedChecksum}
                  onChange={(e) => setExpectedChecksum(e.target.value)}
                  placeholder="Verify provenance digest before load"
                />
              </div>
              <div>
                <label className="field-label">Existing Evaluation Metrics JSON (optional)</label>
                <input
                  className="input mono"
                  value={metricsJson}
                  onChange={(e) => setMetricsJson(e.target.value)}
                  placeholder='{"f1_score": 0.89, "accuracy": 0.90}'
                />
              </div>
            </div>

            <div>
              <label className="field-label">Dependency Versions JSON (optional)</label>
              <input
                className="input mono"
                value={dependencyVersionsJson}
                onChange={(e) => setDependencyVersionsJson(e.target.value)}
                placeholder='{"numpy": "2.2.0", "pandas": "2.2.3"}'
              />
            </div>

            <div>
              <label className="field-label">Sample Input JSON (Mandatory Smoke-Test Prediction)</label>
              <textarea
                className="textarea mono"
                rows={4}
                value={sampleInputJson}
                onChange={(e) => setSampleInputJson(e.target.value)}
                required
              />
            </div>

            {validationError && (
              <div className="panel-elevated" style={{ borderColor: "var(--danger)", color: "var(--danger)", fontSize: 13 }}>
                {validationError}
              </div>
            )}

            <button className="btn btn-primary" type="submit" disabled={submitting}>
              <ShieldCheck size={15} />
              {submitting ? "Validating & Registering..." : "Validate & Import Model"}
            </button>
          </form>
        </div>

        <div style={{ display: "grid", gap: 16, minWidth: 0 }}>
          {importedResult && (
            <div className="card" style={{ borderColor: "var(--success)", minWidth: 0 }}>
              <div className="card-header">
                <div>
                  <span className="badge badge-success">
                    <CheckCircle2 size={12} /> Imported & Validated
                  </span>
                  <h2 className="card-title" style={{ marginTop: 6 }}>
                    Version {importedResult.version_tag} — {importedResult.algorithm}
                  </h2>
                </div>
                <div style={{ display: "flex", gap: 8 }}>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={() => handleDeployImported(importedResult.id)}
                  >
                    <Rocket size={13} /> Deploy Now
                  </button>
                  <Link className="btn btn-secondary btn-sm" to="/registry">
                    Registry <ArrowRight size={13} />
                  </Link>
                </div>
              </div>
              <div className="panel-elevated" style={{ fontSize: 13, display: "grid", gap: 6, minWidth: 0 }}>
                <div>
                  <strong>Origin:</strong> <StatusBadge label={importedResult.origin} /> ·{" "}
                  <strong>Framework:</strong> {importedResult.framework} {importedResult.framework_version || ""}
                </div>
                <div className="mono" style={{ fontSize: 12, overflowWrap: "anywhere", wordBreak: "break-all" }}>
                  SHA-256: {importedResult.artifact_checksum}
                </div>
                <div>
                  <strong>Smoke Test Output:</strong>{" "}
                  <span className="mono">
                    {JSON.stringify(importedResult.import_metadata?.validation_checks?.smoke_test_output)}
                  </span>
                </div>
                <div>
                  <strong>Evaluation Metrics:</strong>{" "}
                  {importedResult.primary_metric_value !== null && importedResult.primary_metric_value !== undefined
                    ? `${importedResult.primary_metric_name} = ${Number(importedResult.primary_metric_value).toFixed(4)}`
                    : "Not provided (never fabricated)"}
                </div>
              </div>
            </div>
          )}

          <div className="card" style={{ minWidth: 0 }}>
            <div className="card-header">
              <div>
                <h2 className="card-title">Imported Model Registration History</h2>
                <p className="card-subtitle">
                  All imported models share the unified Model Registry, deployment endpoint, and Cloud Watchdog monitoring.
                </p>
              </div>
            </div>

            {importedVersions.length === 0 ? (
              <EmptyState
                title="No imported models yet"
                description="Upload a trusted Scikit-learn .joblib pipeline on the left to validate security and register it."
              />
            ) : (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Model / Version</th>
                      <th>Algorithm</th>
                      <th>Task</th>
                      <th>Provided Metric</th>
                      <th>Status</th>
                      <th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {importedVersions.map((ver) => (
                      <tr key={ver.id}>
                        <td>
                          <strong>{modelMap[ver.model_id]?.name || `Model #${ver.model_id}`}</strong>
                          <div className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                            {ver.version_tag} · {ver.import_metadata?.original_filename || "imported.joblib"}
                          </div>
                        </td>
                        <td className="mono">{ver.algorithm}</td>
                        <td>{ver.task_type}</td>
                        <td className="mono">
                          {ver.primary_metric_value !== null && ver.primary_metric_value !== undefined
                            ? `${ver.primary_metric_name}: ${Number(ver.primary_metric_value).toFixed(4)}`
                            : "Not provided"}
                        </td>
                        <td>
                          <StatusBadge label={ver.status} />
                        </td>
                        <td>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => handleDeployImported(ver.id)}
                          >
                            <Rocket size={12} /> Deploy
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      </div>
    </PageStateGate>
  );
}
