import React, { useEffect, useState } from "react";
import { Code2, FormInput, Play, Sparkles } from "lucide-react";
import { apiClient, extractApiError } from "../api/client";
import PlotlyChart from "../components/PlotlyChart";
import StatusBadge from "../components/StatusBadge";
import { EmptyState, PageStateGate } from "../components/StateBoundary";
import { useApp } from "../context/AppContext";
import { useLiveQuery } from "../hooks/useLiveQuery";

export default function PredictionsPage() {
  const { showToast } = useApp();

  const [selectedModelVersionId, setSelectedModelVersionId] = useState("");
  const [inputMode, setInputMode] = useState("form");
  const [formValues, setFormValues] = useState({});
  const [payloadText, setPayloadText] = useState("{}");
  const [batchPayloadText, setBatchPayloadText] = useState("[]");
  const [predictionResult, setPredictionResult] = useState(null);
  const [batchResults, setBatchResults] = useState(null);
  const [validationError, setValidationError] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [feedbackDraft, setFeedbackDraft] = useState({});
  const [localShap, setLocalShap] = useState(null);
  const [loadingShap, setLoadingShap] = useState(false);

  const { data, loading, error, reload } = useLiveQuery(async () => {
    const [deploymentsResp, logsResp] = await Promise.all([
      apiClient.get("/deployments/detailed?active_only=true"),
      apiClient.get("/predictions?limit=50"),
    ]);
    return {
      activeDeployments: deploymentsResp.data || [],
      logs: logsResp.data || [],
    };
  });

  const activeDeployments = data?.activeDeployments || [];
  const chosenVersionId =
    selectedModelVersionId || activeDeployments[0]?.model_version_id || "";
  const activeDep = activeDeployments.find(
    (d) => String(d.model_version_id) === String(chosenVersionId)
  );

  useEffect(() => {
    if (!activeDep) return;
    const initial = {};
    (activeDep.feature_columns || []).forEach((col) => {
      initial[col] = "";
    });
    setFormValues(initial);
    setPayloadText(JSON.stringify(initial, null, 2));
    setBatchPayloadText(JSON.stringify([initial, initial], null, 2));
    setPredictionResult(null);
    setBatchResults(null);
    setValidationError("");
  }, [activeDep?.model_version_id]);

  const handleFieldChange = (col, val) => {
    const updated = { ...formValues, [col]: val };
    setFormValues(updated);
    setPayloadText(JSON.stringify(updated, null, 2));
  };

  const handlePredict = async (e) => {
    e.preventDefault();
    setValidationError("");

    if (!chosenVersionId) {
      showToast("Deploy a model first before submitting predictions.", "warning");
      return;
    }

    if (inputMode === "batch") {
      let batchArr;
      try {
        batchArr = JSON.parse(batchPayloadText);
        if (!Array.isArray(batchArr) || batchArr.length === 0) {
          setValidationError("Batch payload must be a non-empty JSON array of feature objects.");
          return;
        }
      } catch (err) {
        setValidationError(`Invalid Batch JSON: ${err.message}`);
        return;
      }
      setSubmitting(true);
      try {
        const resp = await apiClient.post("/predictions/predict/batch", {
          model_version_id: Number(chosenVersionId),
          records: batchArr,
        });
        setBatchResults(resp.data || []);
        setPredictionResult(resp.data?.[0] || null);
        showToast(`Executed batch inference for ${resp.data?.length || 0} records.`, "success");
        reload();
      } catch (err) {
        const msg = extractApiError(err, "Batch prediction request failed.");
        setValidationError(msg);
        showToast(msg, "warning");
      } finally {
        setSubmitting(false);
      }
      return;
    }

    let featuresPayload;
    if (inputMode === "json") {
      try {
        featuresPayload = JSON.parse(payloadText);
      } catch (err) {
        setValidationError(`Invalid JSON: ${err.message}`);
        return;
      }
    } else {
      featuresPayload = { ...formValues };
      const numSet = new Set(activeDep?.numeric_columns || []);
      for (const col of activeDep?.feature_columns || []) {
        const raw = featuresPayload[col];
        if (raw === "" || raw === undefined || raw === null) {
          setValidationError(`Please enter a value for feature "${col}".`);
          return;
        }
        if (numSet.has(col)) {
          const parsedNum = Number(raw);
          if (Number.isNaN(parsedNum)) {
            setValidationError(`Feature "${col}" requires a numeric value.`);
            return;
          }
          featuresPayload[col] = parsedNum;
        }
      }
    }

    setSubmitting(true);
    try {
      const resp = await apiClient.post("/predictions/predict", {
        model_version_id: Number(chosenVersionId),
        features: featuresPayload,
      });
      setBatchResults(null);
      setPredictionResult(resp.data);
      showToast(`Prediction #${resp.data.id} executed cleanly.`, "success");
      reload();
    } catch (err) {
      const msg = extractApiError(err, "Prediction request failed.");
      setValidationError(msg);
      showToast(msg, "warning");
    } finally {
      setSubmitting(false);
    }
  };

  const handleAttachFeedback = async (recordId) => {
    const val = feedbackDraft[recordId];
    if (val === undefined || val === "") return;
    try {
      const numericVal = !Number.isNaN(Number(val)) ? Number(val) : val;
      await apiClient.post(`/predictions/${recordId}/feedback`, {
        actual_value: numericVal,
      });
      showToast(`Ground-truth label recorded for Prediction #${recordId}.`, "success");
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Failed to record feedback."), "warning");
    }
  };

  const handleExplainPrediction = async (recordId) => {
    setLoadingShap(true);
    try {
      const resp = await apiClient.get(`/predictions/${recordId}/explain`);
      setLocalShap(resp.data);
      showToast(`Computed local SHAP explanation for Prediction #${recordId}.`, "success");
    } catch (err) {
      showToast(extractApiError(err, "SHAP explanation failed."), "warning");
    } finally {
      setLoadingShap(false);
    }
  };

  const logs = data?.logs || [];

  return (
    <PageStateGate
      sectionName="Predictions"
      liveLoading={loading}
      liveError={error}
      onRetryLive={reload}
      emptyTitle="No inference requests logged yet"
      emptyDescription="Deploy a model and enter feature values to execute real-time predictions."
    >
      <div className="grid-split-ops">
        <form className="card" onSubmit={handlePredict}>
          <div className="card-header">
            <div>
              <h2 className="card-title">Live Inference Sandbox</h2>
              <p className="card-subtitle">
                Applies the saved training preprocessing pipeline &amp; Joblib model
              </p>
            </div>
            <div className="tab-bar">
              <button
                type="button"
                className={`tab-btn ${inputMode === "form" ? "active" : ""}`}
                onClick={() => setInputMode("form")}
              >
                <FormInput size={12} /> Form
              </button>
              <button
                type="button"
                className={`tab-btn ${inputMode === "json" ? "active" : ""}`}
                onClick={() => setInputMode("json")}
              >
                <Code2 size={12} /> JSON
              </button>
              <button
                type="button"
                className={`tab-btn ${inputMode === "batch" ? "active" : ""}`}
                onClick={() => setInputMode("batch")}
              >
                <Code2 size={12} /> Batch
              </button>
            </div>
          </div>

          {activeDeployments.length === 0 ? (
            <EmptyState
              title="No deployed models available"
              description="Deploy a trained model version on Deployments first."
            />
          ) : (
            <>
              <div style={{ marginBottom: 14 }}>
                <label className="field-label" htmlFor="pred-model">
                  Target Production Endpoint
                </label>
                <select
                  id="pred-model"
                  className="select"
                  value={chosenVersionId}
                  onChange={(e) => setSelectedModelVersionId(e.target.value)}
                >
                  {activeDeployments.map((dep) => (
                    <option key={dep.id} value={dep.model_version_id}>
                      {dep.model_name} ({dep.version_tag}) — {dep.algorithm} [{dep.task_type}]
                    </option>
                  ))}
                </select>
              </div>

              {inputMode === "form" && activeDep ? (
                <div className="grid-2" style={{ gap: 12 }}>
                  {(activeDep.feature_columns || []).map((col) => {
                    const isNum = (activeDep.numeric_columns || []).includes(col);
                    return (
                      <div key={col}>
                        <label className="field-label" htmlFor={`feat-${col}`}>
                          {col}{" "}
                          <span style={{ color: "var(--text-muted)", fontWeight: 400 }}>
                            ({isNum ? "float" : "category"})
                          </span>
                        </label>
                        <input
                          id={`feat-${col}`}
                          className="input"
                          type={isNum ? "number" : "text"}
                          step="any"
                          value={formValues[col] ?? ""}
                          onChange={(e) => handleFieldChange(col, e.target.value)}
                          placeholder={isNum ? "0.0" : "value"}
                          required
                        />
                      </div>
                    );
                  })}
                </div>
              ) : inputMode === "batch" ? (
                <textarea
                  className="textarea mono"
                  rows={8}
                  value={batchPayloadText}
                  onChange={(e) => setBatchPayloadText(e.target.value)}
                  aria-label="Batch prediction JSON array payload"
                />
              ) : (
                <textarea
                  className="textarea mono"
                  rows={8}
                  value={payloadText}
                  onChange={(e) => setPayloadText(e.target.value)}
                  aria-label="Prediction feature JSON payload"
                />
              )}

              {validationError && (
                <div className="banner banner-danger" style={{ marginTop: 12 }} role="alert">
                  {validationError}
                </div>
              )}

              <div style={{ marginTop: 14, display: "flex", justifyContent: "flex-end" }}>
                <button type="submit" className="btn btn-primary" disabled={submitting}>
                  <Play size={14} /> {submitting ? "Executing..." : "Run Inference"}
                </button>
              </div>
            </>
          )}
        </form>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Inference Output</h2>
              <p className="card-subtitle">Real-time prediction &amp; probability distribution</p>
            </div>
            <Sparkles size={17} style={{ color: "var(--accent)" }} />
          </div>

          {predictionResult ? (
            <div style={{ display: "grid", gap: 12 }}>
              <div className="panel-elevated" style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 10 }}>
                <div>
                  <div className="kpi-label">
                    Predicted Output ({activeDep?.target_column || "target"})
                  </div>
                  <div className="mono" style={{ fontSize: 30, fontWeight: 700, marginTop: 6 }}>
                    {String(predictionResult.predicted_value)}
                  </div>
                </div>
                <div style={{ display: "grid", gap: 6, justifyItems: "end" }}>
                  <StatusBadge label={predictionResult.detection_status || "Normal"} />
                  {predictionResult.anomaly_score !== null && predictionResult.anomaly_score !== undefined && (
                    <span className="mono" style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                      OOD Score: {Number(predictionResult.anomaly_score).toFixed(3)} ({predictionResult.is_ood ? "Anomaly" : "Inlier"})
                    </span>
                  )}
                </div>
              </div>

              {predictionResult.prediction_probabilities ? (
                <div className="panel-elevated">
                  <div className="field-label">
                    Class Probabilities (Uncalibrated · Max Confidence:{" "}
                    {predictionResult.prediction_confidence !== null && predictionResult.prediction_confidence !== undefined
                      ? `${(Number(predictionResult.prediction_confidence) * 100).toFixed(1)}%`
                      : "-"}
                    )
                  </div>
                  <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                    {Object.entries(predictionResult.prediction_probabilities).map(([cls, prob]) => (
                      <StatusBadge
                        key={cls}
                        label={`Class ${cls}: ${(Number(prob) * 100).toFixed(1)}%`}
                        tone="badge-info"
                      />
                    ))}
                  </div>
                </div>
              ) : (
                <div className="panel-elevated" style={{ fontSize: 12, color: "var(--text-muted)" }}>
                  Probability Confidence: Not applicable ({activeDep?.task_type || "regression"} point estimate; no fabricated confidence).
                </div>
              )}

              {batchResults && batchResults.length > 1 && (
                <div className="panel-elevated" style={{ fontSize: 12.5 }}>
                  <strong>Batch Summary:</strong> Scored {batchResults.length} records · OOD flagged:{" "}
                  <span className="mono">{batchResults.filter((r) => r.is_ood).length}</span>
                </div>
              )}

              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                <span className="mono" style={{ fontSize: 12, color: "var(--text-muted)" }}>
                  Record #{predictionResult.id} · ModelVersion #{predictionResult.model_version_id} ·{" "}
                  {predictionResult.latency_ms} ms
                </span>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={loadingShap}
                  onClick={() => handleExplainPrediction(predictionResult.id)}
                >
                  {loadingShap ? "Explaining..." : "Explain with SHAP"}
                </button>
              </div>
            </div>
          ) : (
            <EmptyState
              title="Ready for inference"
              description="Submit feature inputs on the left to inspect predicted values, class probabilities, and latency."
            />
          )}
        </div>
      </div>

      {localShap && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">
                Local SHAP Prediction Explanation (Record #{localShap.prediction_id})
              </h2>
              <p className="card-subtitle">
                Explainer: <span className="mono">{localShap.explainer}</span> · Base value:{" "}
                <span className="mono">{localShap.base_value}</span> · Predicted:{" "}
                <strong className="mono">{String(localShap.predicted_value)}</strong>
              </p>
            </div>
          </div>
          <PlotlyChart
            data={[
              {
                x: localShap.contributions.map((c) => c.shap_value),
                y: localShap.contributions.map((c) => {
                  const val =
                    typeof c.feature_value === "number"
                      ? Number(c.feature_value).toFixed(3)
                      : String(c.feature_value ?? "-");
                  return `${c.feature} (${val})`;
                }),
                type: "bar",
                orientation: "h",
                marker: {
                  color: localShap.contributions.map((c) =>
                    c.shap_value >= 0 ? "#0d9488" : "#dc2626"
                  ),
                },
              },
            ]}
            layout={{
              margin: { l: 190, r: 20, t: 12, b: 36 },
              yaxis: { autorange: "reversed" },
              xaxis: { title: "SHAP Contribution to Output" },
              showlegend: false,
            }}
            height={240}
          />
        </div>
      )}

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Prediction Audit Log &amp; Ground-Truth Feedback</h2>
            <p className="card-subtitle">
              Persisted inference traffic with optional label attachment for live performance evaluation
            </p>
          </div>
          <StatusBadge label={`${logs.length} record(s)`} tone="badge-neutral" />
        </div>

        {logs.length === 0 ? (
          <EmptyState title="No predictions recorded yet" description="Execute predictions above to log traffic." />
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Version</th>
                  <th>Inputs</th>
                  <th>Predicted</th>
                  <th>Detection &amp; Conf</th>
                  <th>Latency</th>
                  <th>Ground Truth</th>
                  <th>Explain</th>
                  <th>Timestamp</th>
                </tr>
              </thead>
              <tbody>
                {logs.map((rec) => (
                  <tr key={rec.id}>
                    <td className="mono">#{rec.id}</td>
                    <td className="mono">v#{rec.model_version_id}</td>
                    <td className="mono" style={{ maxWidth: 230, overflow: "hidden", textOverflow: "ellipsis" }}>
                      {JSON.stringify(rec.input_features)}
                    </td>
                    <td className="mono" style={{ fontWeight: 700 }}>{String(rec.predicted_value)}</td>
                    <td>
                      <div style={{ display: "flex", gap: 5, alignItems: "center", flexWrap: "wrap" }}>
                        <StatusBadge label={rec.detection_status || "Normal"} />
                        {rec.prediction_confidence !== null && rec.prediction_confidence !== undefined && (
                          <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                            {(Number(rec.prediction_confidence) * 100).toFixed(0)}%
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="mono">{rec.latency_ms} ms</td>
                    <td>
                      {rec.is_labeled ? (
                        <StatusBadge label={`Actual: ${rec.actual_value}`} tone="badge-success" />
                      ) : (
                        <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
                          <input
                            className="input"
                            style={{ width: 72, padding: "4px 6px" }}
                            placeholder="Label"
                            value={feedbackDraft[rec.id] ?? ""}
                            onChange={(e) =>
                              setFeedbackDraft((prev) => ({ ...prev, [rec.id]: e.target.value }))
                            }
                            aria-label={`Ground truth for prediction ${rec.id}`}
                          />
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => handleAttachFeedback(rec.id)}
                          >
                            Save
                          </button>
                        </div>
                      )}
                    </td>
                    <td>
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={loadingShap}
                        onClick={() => handleExplainPrediction(rec.id)}
                      >
                        SHAP
                      </button>
                    </td>
                    <td className="mono">{new Date(rec.created_at).toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </PageStateGate>
  );
}
