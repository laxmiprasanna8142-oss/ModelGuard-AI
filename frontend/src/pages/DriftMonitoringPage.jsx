import React, { useEffect, useState } from "react";
import { Activity, Database, Info, Radio, Upload } from "lucide-react";
import { apiClient, extractApiError } from "../api/client";
import MetricCard from "../components/MetricCard";
import PlotlyChart from "../components/PlotlyChart";
import StatusBadge from "../components/StatusBadge";
import { EmptyState, PageStateGate } from "../components/StateBoundary";
import { useApp } from "../context/AppContext";
import { useLiveQuery } from "../hooks/useLiveQuery";

function buildFeatureExplanation(feature, psi, dist, missingInfo) {
  const severity =
    psi >= 0.25 ? "Severe distribution shift" : psi >= 0.1 ? "Moderate distribution shift" : "Within baseline range";
  const parts = [`PSI = ${psi.toFixed(3)} (${severity}).`];
  if (dist?.labels?.length > 0 && dist?.reference_pct && dist?.current_pct) {
    let maxIdx = 0;
    let maxDelta = 0;
    dist.labels.forEach((_, idx) => {
      const delta = (Number(dist.current_pct[idx]) || 0) - (Number(dist.reference_pct[idx]) || 0);
      if (Math.abs(delta) > Math.abs(maxDelta)) {
        maxDelta = delta;
        maxIdx = idx;
      }
    });
    const sign = maxDelta >= 0 ? "+" : "";
    parts.push(
      `Largest shift in "${dist.labels[maxIdx]}" (${sign}${maxDelta.toFixed(1)}% vs reference).`
    );
  }
  if (missingInfo) {
    const missDelta =
      (Number(missingInfo.current_missing_pct) || 0) -
      (Number(missingInfo.reference_missing_pct) || 0);
    if (Math.abs(missDelta) >= 0.5) {
      parts.push(`Missing rate changed by ${missDelta >= 0 ? "+" : ""}${missDelta.toFixed(1)}%.`);
    }
  }
  return parts.join(" ");
}

export default function DriftMonitoringPage() {
  const { showToast } = useApp();

  const [running, setRunning] = useState(false);
  const [simulating, setSimulating] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [driftIntensity, setDriftIntensity] = useState("severe");
  const [includeLabels, setIncludeLabels] = useState(false);
  const [simSamples, setSimSamples] = useState(50);
  const [incomingFile, setIncomingFile] = useState(null);
  const [selectedFeature, setSelectedFeature] = useState("");

  const { data, loading, error, reload } = useLiveQuery(async () => {
    const [reportsResp, sourcesResp, eventsResp] = await Promise.all([
      apiClient.get("/monitoring/drift/reports?limit=30"),
      apiClient.get("/monitoring/data-sources").catch(() => ({ data: null })),
      apiClient.get("/monitoring/unexpected-events?limit=30").catch(() => ({ data: [] })),
    ]);
    return {
      reports: reportsResp.data || [],
      sources: sourcesResp.data,
      unexpectedEvents: eventsResp.data || [],
    };
  });

  const liveReports = data?.reports || [];
  const latestReport = liveReports[0] || null;
  const sources = data?.sources;
  const unexpectedEvents = data?.unexpectedEvents || [];

  const distMap = latestReport?.feature_distributions || {};
  const distFeatures = Object.keys(distMap);

  useEffect(() => {
    if (distFeatures.length > 0 && !distFeatures.includes(selectedFeature)) {
      setSelectedFeature(distFeatures[0]);
    }
  }, [distFeatures, selectedFeature]);

  const handleSimulateStream = async () => {
    setSimulating(true);
    try {
      const resp = await apiClient.post("/monitoring/incoming/simulate", {
        n_samples: Number(simSamples),
        drift_intensity: driftIntensity,
        include_labels: includeLabels,
      });
      showToast(
        `Simulated ${resp.data.rows_ingested} incoming rows (drift=${resp.data.drift_intensity}, labeled=${resp.data.labeled_rows}).`,
        "success"
      );
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Simulation failed."), "warning");
    } finally {
      setSimulating(false);
    }
  };

  const handleUploadIncoming = async (e) => {
    e.preventDefault();
    if (!incomingFile) {
      showToast("Select an incoming CSV batch first.", "warning");
      return;
    }
    setUploading(true);
    try {
      const formData = new FormData();
      formData.append("file", incomingFile);
      const resp = await apiClient.post("/monitoring/incoming/upload", formData);
      showToast(
        `Ingested ${resp.data.rows_ingested} incoming rows (${resp.data.labeled_rows} labeled).`,
        "success"
      );
      setIncomingFile(null);
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Incoming CSV upload failed."), "warning");
    } finally {
      setUploading(false);
    }
  };

  const handleRunDrift = async () => {
    setRunning(true);
    try {
      const resp = await apiClient.post("/monitoring/drift/run", { window_size: 200 });
      showToast(
        `Drift check complete: max PSI = ${resp.data.max_psi.toFixed(3)} (${resp.data.affected_features.length} affected).`,
        resp.data.dataset_drift_detected ? "warning" : "success"
      );
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Drift check failed."), "warning");
    } finally {
      setRunning(false);
    }
  };

  const statTests =
    latestReport?.evidently_summary?.statistical_tests ||
    latestReport?.dataset_comparison?.statistical_tests ||
    {};
  const oodSummary = latestReport?.evidently_summary?.ood_summary || null;
  const confidenceSummary = latestReport?.evidently_summary?.confidence_summary || null;
  const detectionStatuses = latestReport?.evidently_summary?.detection_statuses || [];

  const featureRows = Object.entries(latestReport?.feature_psi || {}).map(([feature, psi]) => ({
    feature,
    psi: Number(psi),
    statTest: statTests[feature] || null,
  }));

  const activeDist = selectedFeature ? distMap[selectedFeature] : null;
  const predDrift = latestReport?.prediction_drift;
  const missingChanges = latestReport?.missing_value_changes;
  const missingCols = Object.keys(missingChanges?.per_feature || {});
  const perfSummary = latestReport?.performance_summary;
  const schemaChanges =
    latestReport?.dataset_comparison?.schema_changes ||
    latestReport?.evidently_summary?.schema_changes ||
    (latestReport
      ? {
          schema_changed: false,
          missing_features: [],
          unexpected_features: [],
          dtype_mismatches: [],
        }
      : null);

  return (
    <PageStateGate
      sectionName="Drift Intelligence Studio"
      liveLoading={loading}
      liveError={error}
      onRetryLive={reload}
      emptyTitle="No drift intelligence reports yet"
      emptyDescription="Ingest incoming data and run Evidently + PSI drift analysis to compare distributions."
    >
      {/* Reference vs Incoming Separation Strip */}
      {sources && (
        <div className="grid-2">
          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Reference Training Baseline</h2>
                <p className="card-subtitle">Immutable split used to fit training pipeline</p>
              </div>
              <Database size={17} style={{ color: "var(--info)" }} />
            </div>
            <div className="mono" style={{ fontSize: 12.5 }}>
              <strong>{sources.reference_dataset.name}</strong> · Rows:{" "}
              {sources.reference_dataset.row_count} · Baseline Missing:{" "}
              {(sources.reference_dataset.missing_rate * 100).toFixed(2)}%
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Incoming Production Stream</h2>
                <p className="card-subtitle">Active production version inference window</p>
              </div>
              <Radio size={17} style={{ color: "var(--accent)" }} />
            </div>
            <div className="mono" style={{ fontSize: 12.5 }}>
              Incoming: <strong>{sources.incoming_production_data.total_records}</strong> · Labeled:{" "}
              {sources.incoming_production_data.labeled_records} · Unlabeled:{" "}
              {sources.incoming_production_data.unlabeled_records}
            </div>
          </div>
        </div>
      )}

      {/* Batch Ingestion & Demonstration Stream Controls */}
      <div className="grid-2">
        <form className="card" onSubmit={handleUploadIncoming}>
          <div className="card-header">
            <div>
              <h2 className="card-title">Ingest Incoming Production CSV</h2>
              <p className="card-subtitle">Upload new inference batches via /monitoring/incoming/upload</p>
            </div>
          </div>
          <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
            <input
              type="file"
              accept=".csv"
              className="input"
              style={{ flex: 1 }}
              onChange={(e) => setIncomingFile(e.target.files?.[0] || null)}
            />
            <button type="submit" className="btn btn-primary" disabled={uploading}>
              <Upload size={14} /> {uploading ? "Uploading..." : "Ingest CSV"}
            </button>
          </div>
        </form>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Simulated Stream (Demonstration Tool) &amp; Drift Runner</h2>
              <p className="card-subtitle">Explicit demonstration generator for testing Watchdog drift reactions</p>
            </div>
            <button type="button" className="btn btn-primary" onClick={handleRunDrift} disabled={running}>
              <Activity size={14} /> {running ? "Analyzing..." : "Run Drift Check"}
            </button>
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            <select
              className="select select-inline"
              value={driftIntensity}
              onChange={(e) => setDriftIntensity(e.target.value)}
              aria-label="Simulated drift intensity"
            >
              <option value="none">Simulate: No Drift</option>
              <option value="moderate">Simulate: Moderate Drift</option>
              <option value="severe">Simulate: Severe Drift</option>
            </select>
            <input
              type="number"
              className="input"
              style={{ width: 82 }}
              min="10"
              max="500"
              value={simSamples}
              onChange={(e) => setSimSamples(e.target.value)}
              aria-label="Simulated sample count"
            />
            <label style={{ display: "inline-flex", alignItems: "center", gap: 5, fontSize: 12 }}>
              <input
                type="checkbox"
                checked={includeLabels}
                onChange={(e) => setIncludeLabels(e.target.checked)}
              />
              <span>Include labels</span>
            </label>
            <button type="button" className="btn btn-sm" onClick={handleSimulateStream} disabled={simulating}>
              {simulating ? "Simulating..." : "Simulate Batch"}
            </button>
          </div>
        </div>
      </div>

      {/* Distinct 3-Condition Diagnostic Breakdown */}
      {latestReport && (
        <>
          {schemaChanges && (
            <div className={`banner ${schemaChanges.schema_changed ? "banner-warning" : "banner-success"}`}>
              <div>
                <strong>Schema Integrity Check:</strong>{" "}
                {schemaChanges.schema_changed
                  ? `Schema shift detected — missing: [${(schemaChanges.missing_features || []).join(", ") || "none"}], unexpected: [${(schemaChanges.unexpected_features || []).join(", ") || "none"}], dtype mismatches: [${(schemaChanges.dtype_mismatches || []).join(", ") || "none"}].`
                  : "Incoming production features match the reference training schema and dtypes cleanly."}
              </div>
              <StatusBadge
                label={schemaChanges.schema_changed ? "SCHEMA SHIFT" : "SCHEMA MATCH"}
                tone={schemaChanges.schema_changed ? "badge-warning" : "badge-success"}
              />
            </div>
          )}

          <div className="grid-3">
            <div className="card">
              <div className="card-header" style={{ marginBottom: 8 }}>
                <span className="kpi-label">1. Feature Data Drift</span>
                <StatusBadge
                  label={latestReport.dataset_drift_detected ? "DRIFT DETECTED" : "STABLE"}
                  tone={latestReport.dataset_drift_detected ? "badge-danger" : "badge-success"}
                />
              </div>
              <div className="kpi-value">PSI {latestReport.max_psi.toFixed(3)}</div>
              <div className="kpi-foot" style={{ marginTop: 6 }}>
                {(latestReport.drift_share * 100).toFixed(1)}% features shifted · Affected:{" "}
                <span className="mono">
                  {latestReport.affected_features?.join(", ") || "None"}
                </span>
              </div>
            </div>

            <div className="card">
              <div className="card-header" style={{ marginBottom: 8 }}>
                <span className="kpi-label">2. Prediction Output Drift</span>
                <StatusBadge
                  label={
                    !predDrift?.available
                      ? "UNAVAILABLE"
                      : predDrift.drift_detected
                        ? "SHIFTED"
                        : "STABLE"
                  }
                  tone={
                    !predDrift?.available
                      ? "badge-neutral"
                      : predDrift.drift_detected
                        ? "badge-warning"
                        : "badge-success"
                  }
                />
              </div>
              <div className="kpi-value">
                {predDrift?.available ? `PSI ${predDrift.prediction_psi.toFixed(3)}` : "N/A"}
              </div>
              <div className="kpi-foot" style={{ marginTop: 6 }}>
                Measures model output shift independently from ground-truth accuracy.
              </div>
            </div>

            <div className="card">
              <div className="card-header" style={{ marginBottom: 8 }}>
                <span className="kpi-label">3. Confirmed Performance Degradation</span>
                <StatusBadge
                  label={
                    perfSummary?.status !== "AVAILABLE"
                      ? "PENDING LABELS"
                      : perfSummary.performance_degraded
                        ? "DEGRADED"
                        : "HEALTHY"
                  }
                  tone={
                    perfSummary?.status !== "AVAILABLE"
                      ? "badge-info"
                      : perfSummary.performance_degraded
                        ? "badge-danger"
                        : "badge-success"
                  }
                />
              </div>
              <div className="kpi-value">
                {perfSummary?.status === "AVAILABLE"
                  ? `${perfSummary.live_metric_value?.toFixed(3)}`
                  : "Unassessed"}
              </div>
              <div className="kpi-foot" style={{ marginTop: 6 }}>
                {perfSummary?.message ||
                  "Data drift never assumes metric drop until labeled outcomes confirm it."}
              </div>
            </div>
          </div>

          {/* Interactive Distribution & PSI Visuals */}
          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Feature PSI Comparison</h2>
                  <p className="card-subtitle">&lt; 0.10 Stable · 0.10–0.25 Warning · &ge; 0.25 Critical</p>
                </div>
              </div>
              {featureRows.length === 0 ? (
                <EmptyState title="No feature PSI values" description="Run drift analysis first." />
              ) : (
                <PlotlyChart
                  data={[
                    {
                      x: featureRows.map((f) => f.feature),
                      y: featureRows.map((f) => f.psi),
                      type: "bar",
                      name: "Feature PSI",
                      marker: {
                        color: featureRows.map((f) =>
                          f.psi >= 0.25 ? "#f43f5e" : f.psi >= 0.1 ? "#f59e0b" : "#10b981"
                        ),
                      },
                    },
                    {
                      x: featureRows.map((f) => f.feature),
                      y: featureRows.map(() => 0.25),
                      type: "scatter",
                      mode: "lines",
                      name: "Critical (0.25)",
                      line: { color: "#f43f5e", dash: "dash" },
                    },
                    {
                      x: featureRows.map((f) => f.feature),
                      y: featureRows.map(() => 0.1),
                      type: "scatter",
                      mode: "lines",
                      name: "Warning (0.10)",
                      line: { color: "#f59e0b", dash: "dot" },
                    },
                  ]}
                  layout={{ yaxis: { title: "PSI" } }}
                  height={290}
                />
              )}
            </div>

            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Reference vs. Incoming Distribution</h2>
                  <p className="card-subtitle">Compare baseline bins vs current production window</p>
                </div>
                {distFeatures.length > 0 && (
                  <select
                    className="select select-inline"
                    value={selectedFeature}
                    onChange={(e) => setSelectedFeature(e.target.value)}
                    aria-label="Select feature distribution to inspect"
                  >
                    {distFeatures.map((f) => (
                      <option key={f} value={f}>
                        {f}
                      </option>
                    ))}
                  </select>
                )}
              </div>
              {activeDist ? (
                <PlotlyChart
                  data={[
                    {
                      x: activeDist.labels,
                      y: activeDist.reference_pct,
                      type: "bar",
                      name: "Reference (%)",
                      marker: { color: "#3b82f6" },
                    },
                    {
                      x: activeDist.labels,
                      y: activeDist.current_pct,
                      type: "bar",
                      name: "Incoming (%)",
                      marker: { color: "#f43f5e" },
                    },
                  ]}
                  layout={{ barmode: "group", yaxis: { title: "Share (%)" } }}
                  height={290}
                />
              ) : (
                <EmptyState
                  title="No distribution comparison"
                  description="Run drift analysis to inspect histogram bin differences."
                />
              )}
            </div>
          </div>

          {/* Feature-Level Explainability */}
          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Feature-Level Drift Explanations</h2>
                <p className="card-subtitle">Automated interpretation of distribution and missingness shifts</p>
              </div>
              <Info size={16} style={{ color: "var(--accent)" }} />
            </div>
            <div className="grid-3">
              {featureRows.map((row) => {
                const dist = distMap[row.feature];
                const miss = missingChanges?.per_feature?.[row.feature];
                const st = row.statTest;
                return (
                  <div
                    key={row.feature}
                    className="panel-elevated"
                    onClick={() => setSelectedFeature(row.feature)}
                    style={{
                      cursor: "pointer",
                      borderColor: selectedFeature === row.feature ? "var(--accent)" : undefined,
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                      <strong className="mono">{row.feature}</strong>
                      <StatusBadge
                        label={`PSI ${row.psi.toFixed(3)}`}
                        tone={
                          row.psi >= 0.25
                            ? "badge-danger"
                            : row.psi >= 0.1
                              ? "badge-warning"
                              : "badge-success"
                        }
                      />
                    </div>
                    <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                      {buildFeatureExplanation(row.feature, row.psi, dist, miss)}
                    </div>
                    {st && (
                      <div className="mono" style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 6 }}>
                        {st.test === "ks_2samp" ? "KS" : "Chi2"}={Number(st.statistic).toFixed(3)} · p={Number(st.p_value).toFixed(4)}{" "}
                        {st.drifted ? "(Significant p < 0.05)" : "(p >= 0.05)"}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>

          {/* OOD (IsolationForest), Classification Confidence & Detection Statuses */}
          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Unexpected Data, OOD &amp; Confidence Signals</h2>
                  <p className="card-subtitle">
                    IsolationForest OOD anomalies, schema checks, and probability confidence monitoring
                  </p>
                </div>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                  {(detectionStatuses.length > 0 ? detectionStatuses : ["Normal"]).map((st) => (
                    <StatusBadge key={st} label={st} />
                  ))}
                </div>
              </div>
              <div className="grid-2" style={{ gap: 10 }}>
                <div className="panel-elevated">
                  <div className="kpi-label">IsolationForest OOD Samples</div>
                  <div className="mono" style={{ fontSize: 20, fontWeight: 700, marginTop: 4 }}>
                    {oodSummary ? `${oodSummary.ood_count} / ${oodSummary.window_size}` : "0 / 0"}
                  </div>
                  <div className="kpi-foot" style={{ marginTop: 4 }}>
                    {oodSummary
                      ? `OOD rate: ${(oodSummary.ood_rate * 100).toFixed(1)}% (warn >= ${(oodSummary.ood_rate_warning_threshold * 100).toFixed(0)}%)`
                      : "Awaiting OOD scoring"}
                  </div>
                </div>
                <div className="panel-elevated">
                  <div className="kpi-label">Prediction Confidence</div>
                  <div className="mono" style={{ fontSize: 20, fontWeight: 700, marginTop: 4 }}>
                    {confidenceSummary?.available
                      ? `${(confidenceSummary.avg_confidence * 100).toFixed(1)}% avg`
                      : "N/A"}
                  </div>
                  <div className="kpi-foot" style={{ marginTop: 4 }}>
                    {confidenceSummary?.available
                      ? `${confidenceSummary.low_confidence_count} low-conf (< ${(confidenceSummary.low_confidence_threshold * 100).toFixed(0)}%). Probabilities uncalibrated.`
                      : confidenceSummary?.calibration_note || "No classification probabilities available."}
                  </div>
                </div>
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Unexpected Data Event Log</h2>
                  <p className="card-subtitle">Classified window and inference anomaly events</p>
                </div>
                <StatusBadge label={`${unexpectedEvents.length} event(s)`} tone="badge-neutral" />
              </div>
              {unexpectedEvents.length === 0 ? (
                <EmptyState
                  title="No unexpected data events"
                  description="Schema invalidities, OOD spikes, drift, and low-confidence events will appear here."
                />
              ) : (
                <div className="table-wrap" style={{ maxHeight: 240, overflowY: "auto" }}>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Classification</th>
                        <th>Source</th>
                        <th>Affected Features</th>
                        <th>Explanation</th>
                      </tr>
                    </thead>
                    <tbody>
                      {unexpectedEvents.slice(0, 15).map((ev) => (
                        <tr key={ev.id}>
                          <td>
                            <StatusBadge label={ev.event_status} />
                          </td>
                          <td className="mono">{ev.check_source}</td>
                          <td className="mono">
                            {(ev.affected_features || []).join(", ") || "-"}
                          </td>
                          <td style={{ fontSize: 12 }}>{ev.explanation}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>

          {/* Prediction Shift, History & Data Quality */}
          <div className="grid-3">
            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Prediction Distribution Shift</h2>
                  <p className="card-subtitle">
                    Output PSI: {predDrift?.prediction_psi?.toFixed(3) ?? "0.000"}
                  </p>
                </div>
              </div>
              {predDrift?.available && predDrift.distribution ? (
                <PlotlyChart
                  data={[
                    {
                      x: predDrift.distribution.labels,
                      y: predDrift.distribution.reference_pct,
                      type: "bar",
                      name: "Reference (%)",
                      marker: { color: "#10b981" },
                    },
                    {
                      x: predDrift.distribution.labels,
                      y: predDrift.distribution.current_pct,
                      type: "bar",
                      name: "Incoming (%)",
                      marker: { color: "#7c3aed" },
                    },
                  ]}
                  layout={{ barmode: "group", yaxis: { title: "Share (%)" } }}
                  height={240}
                />
              ) : (
                <div style={{ color: "var(--text-muted)" }}>Prediction distribution unavailable.</div>
              )}
            </div>

            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Detection History</h2>
                  <p className="card-subtitle">Max PSI &amp; drift share timeline</p>
                </div>
              </div>
              <PlotlyChart
                data={[
                  {
                    x: [...liveReports].reverse().map((r) => new Date(r.created_at).toLocaleTimeString()),
                    y: [...liveReports].reverse().map((r) => r.max_psi),
                    type: "scatter",
                    mode: "lines+markers",
                    name: "Max PSI",
                    line: { color: "#f43f5e" },
                  },
                  {
                    x: [...liveReports].reverse().map((r) => new Date(r.created_at).toLocaleTimeString()),
                    y: [...liveReports].reverse().map((r) => r.drift_share),
                    type: "scatter",
                    mode: "lines+markers",
                    name: "Drift Share",
                    line: { color: "#f59e0b" },
                  },
                ]}
                height={240}
              />
            </div>

            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Missing Value Changes</h2>
                  <p className="card-subtitle">Overall delta: {missingChanges?.overall_delta_pct ?? 0}%</p>
                </div>
              </div>
              <PlotlyChart
                data={[
                  {
                    x: missingCols,
                    y: missingCols.map((c) => missingChanges.per_feature[c].reference_missing_pct),
                    type: "bar",
                    name: "Ref Missing %",
                    marker: { color: "#3b82f6" },
                  },
                  {
                    x: missingCols,
                    y: missingCols.map((c) => missingChanges.per_feature[c].current_missing_pct),
                    type: "bar",
                    name: "Current Missing %",
                    marker: { color: "#f59e0b" },
                  },
                ]}
                layout={{ barmode: "group", yaxis: { title: "Missing (%)" } }}
                height={240}
              />
            </div>
          </div>
        </>
      )}
    </PageStateGate>
  );
}
