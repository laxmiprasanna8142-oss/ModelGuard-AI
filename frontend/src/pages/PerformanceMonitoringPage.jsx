import React, { useMemo, useState } from "react";
import { Activity, BarChart3, CheckCircle2, Info } from "lucide-react";
import { apiClient, extractApiError } from "../api/client";
import MetricCard from "../components/MetricCard";
import PlotlyChart from "../components/PlotlyChart";
import StatusBadge from "../components/StatusBadge";
import { EmptyState, PageStateGate } from "../components/StateBoundary";
import { useApp } from "../context/AppContext";
import { useLiveQuery } from "../hooks/useLiveQuery";

export default function PerformanceMonitoringPage() {
  const { showToast } = useApp();
  const [running, setRunning] = useState(false);
  const [versionFilter, setVersionFilter] = useState("ALL");
  const [dateWindow, setDateWindow] = useState("ALL");

  const { data, loading, error, reload } = useLiveQuery(async () => {
    const [recordsResp, versionsResp, predsResp] = await Promise.all([
      apiClient.get("/monitoring/records?limit=150"),
      apiClient.get("/models/versions"),
      apiClient.get("/predictions?limit=200").catch(() => ({ data: [] })),
    ]);
    return {
      records: recordsResp.data || [],
      versions: versionsResp.data || [],
      predictions: predsResp.data || [],
    };
  });

  const handleRunPerf = async () => {
    setRunning(true);
    try {
      const payload = { window_size: 200 };
      if (versionFilter !== "ALL") {
        payload.model_version_id = Number(versionFilter);
      }
      const resp = await apiClient.post("/monitoring/performance/run", payload);
      if (resp.data.performance_status === "UNAVAILABLE_NO_LABELS") {
        showToast(
          `Performance pending: only ${resp.data.labeled_count} labeled prediction(s) available.`,
          "info"
        );
      } else {
        showToast(
          `Evaluated ${resp.data.labeled_count} labeled samples.`,
          resp.data.performance_degraded ? "warning" : "success"
        );
      }
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Performance check failed."), "warning");
    } finally {
      setRunning(false);
    }
  };

  const versions = data?.versions || [];
  const versionMap = useMemo(
    () => Object.fromEntries(versions.map((v) => [String(v.id), v])),
    [versions]
  );

  const filteredRecords = useMemo(() => {
    const now = Date.now();
    const cutoff =
      dateWindow === "24H"
        ? now - 24 * 3600 * 1000
        : dateWindow === "7D"
          ? now - 7 * 24 * 3600 * 1000
          : 0;
    return (data?.records || []).filter((r) => {
      const matchVersion =
        versionFilter === "ALL" || String(r.model_version_id) === String(versionFilter);
      const matchDate = !cutoff || new Date(r.created_at).getTime() >= cutoff;
      return matchVersion && matchDate;
    });
  }, [data?.records, versionFilter, dateWindow]);

  const filteredPredictions = useMemo(() => {
    return (data?.predictions || []).filter(
      (p) => versionFilter === "ALL" || String(p.model_version_id) === String(versionFilter)
    );
  }, [data?.predictions, versionFilter]);

  const latestAny = filteredRecords[0] || null;
  const labeledRecords = filteredRecords.filter(
    (r) => r.performance_status === "AVAILABLE" && r.live_metric_value !== null
  );
  const latestLabeled = labeledRecords[0] || null;
  const activeVer = latestLabeled
    ? versionMap[String(latestLabeled.model_version_id)]
    : versionFilter !== "ALL"
      ? versionMap[versionFilter]
      : versions[0];

  const orderedLabeled = [...labeledRecords].reverse();
  const perfTraces = [
    {
      x: orderedLabeled.map((r) => new Date(r.created_at).toLocaleTimeString()),
      y: orderedLabeled.map((r) => r.live_metric_value),
      type: "scatter",
      mode: "lines+markers",
      name: "Current Live Metric",
      line: { color: "#3b82f6", width: 2.5 },
    },
    {
      x: orderedLabeled.map((r) => new Date(r.created_at).toLocaleTimeString()),
      y: orderedLabeled.map((r) => r.baseline_metric_value),
      type: "scatter",
      mode: "lines",
      name: "Reference Baseline",
      line: { color: "#10b981", dash: "dash" },
    },
  ];

  // Error / degradation delta over time
  const errorTrendTrace = [
    {
      x: orderedLabeled.map((r) => new Date(r.created_at).toLocaleTimeString()),
      y: orderedLabeled.map((r) => {
        const base = Number(r.baseline_metric_value || 0);
        const live = Number(r.live_metric_value || 0);
        const ver = versionMap[String(r.model_version_id)];
        const isLowerBetter = ver && ["rmse", "mae", "mse"].includes(ver.primary_metric_name);
        return isLowerBetter ? Math.max(0, live - base) : Math.max(0, base - live);
      }),
      type: "bar",
      name: "Degradation Delta",
      marker: { color: "#f43f5e" },
    },
  ];

  // Prediction Distribution from logged predictions
  const predCounts = filteredPredictions.reduce((acc, p) => {
    const k = String(p.predicted_value);
    acc[k] = (acc[k] || 0) + 1;
    return acc;
  }, {});
  const predDistKeys = Object.keys(predCounts).slice(0, 20);

  return (
    <PageStateGate
      sectionName="Performance Analytics"
      liveLoading={loading}
      liveError={error}
      onRetryLive={reload}
      emptyTitle="No performance analytics recorded yet"
      emptyDescription="Attach ground-truth labels to prediction records and evaluate live model performance."
    >
      {/* Filters & Run Control */}
      <div className="card" style={{ padding: "14px 18px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
          <div style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
            <select
              className="select select-inline"
              value={versionFilter}
              onChange={(e) => setVersionFilter(e.target.value)}
              aria-label="Filter analytics by model version"
            >
              <option value="ALL">All Model Versions</option>
              {versions.map((v) => (
                <option key={v.id} value={v.id}>
                  v#{v.id} {v.version_tag} ({v.algorithm})
                </option>
              ))}
            </select>

            <div className="tab-bar">
              {[
                { id: "ALL", label: "All Time" },
                { id: "24H", label: "Last 24h" },
                { id: "7D", label: "Last 7d" },
              ].map((win) => (
                <button
                  key={win.id}
                  type="button"
                  className={`tab-btn ${dateWindow === win.id ? "active" : ""}`}
                  onClick={() => setDateWindow(win.id)}
                >
                  {win.label}
                </button>
              ))}
            </div>
          </div>

          <button type="button" className="btn btn-primary btn-sm" onClick={handleRunPerf} disabled={running}>
            <Activity size={13} /> {running ? "Evaluating..." : "Run Performance Check"}
          </button>
        </div>
      </div>

      {latestAny?.performance_status === "UNAVAILABLE_NO_LABELS" && (
        <div className="banner" role="status">
          <div className="banner-content">
            <Info size={17} style={{ color: "var(--info)" }} />
            <div>
              <strong>Performance Pending Ground-Truth Labels:</strong> {latestAny.labeled_count} labeled
              prediction(s) logged (minimum 5 required). Drift does not imply performance drop.
            </div>
          </div>
          <StatusBadge label="PENDING LABELS" tone="badge-warning" />
        </div>
      )}

      <div className="grid-kpi">
        <MetricCard
          label="Live Primary Metric"
          value={latestLabeled ? latestLabeled.live_metric_value.toFixed(4) : "Pending Labels"}
          footnote={
            latestLabeled
              ? `Baseline: ${latestLabeled.baseline_metric_value?.toFixed(4)}`
              : "Requires >= 5 labeled predictions"
          }
          icon={Activity}
          tone={latestLabeled?.performance_degraded ? "danger" : "success"}
        />
        <MetricCard
          label="Labeled Samples"
          value={latestLabeled?.labeled_count ?? latestAny?.labeled_count ?? 0}
          footnote="Verified ground-truth outcomes"
          icon={CheckCircle2}
          tone="info"
        />
        <MetricCard
          label="Evaluation Snapshots"
          value={filteredRecords.length}
          footnote="Filtered monitoring records"
          icon={BarChart3}
          tone="accent"
        />
        <MetricCard
          label="Predictions Analyzed"
          value={filteredPredictions.length}
          footnote="Matching selected version"
          tone="violet"
        />
      </div>

      {/* Reference vs Current Metrics Breakdown */}
      {latestLabeled?.live_metrics && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">
                Reference vs. Current Performance Breakdown (
                <span className="mono">{activeVer?.task_type || "metrics"}</span>)
              </h2>
              <p className="card-subtitle">Computed strictly from verified ground-truth labels</p>
            </div>
            <StatusBadge
              label={latestLabeled.performance_degraded ? "DEGRADED" : "HEALTHY"}
              tone={latestLabeled.performance_degraded ? "badge-danger" : "badge-success"}
            />
          </div>
          <div className="grid-kpi">
            {Object.entries(latestLabeled.live_metrics)
              .filter(([, val]) => typeof val === "number")
              .map(([k, val]) => {
                const refVal = activeVer?.metrics?.[k];
                return (
                  <div key={k} className="panel-elevated">
                    <div className="kpi-label">{k}</div>
                    <div className="mono" style={{ fontSize: 20, fontWeight: 700, marginTop: 4 }}>
                      {Number(val).toFixed(4)}
                    </div>
                    <div className="mono" style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 2 }}>
                      {typeof refVal === "number" ? `Baseline: ${refVal.toFixed(4)}` : "Live evaluation"}
                    </div>
                  </div>
                );
              })}
          </div>
        </div>
      )}

      {/* Charts */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Performance Over Time</h2>
              <p className="card-subtitle">Rolling live score vs validation baseline</p>
            </div>
          </div>
          {labeledRecords.length === 0 ? (
            <EmptyState
              title="Awaiting labeled outcomes"
              description="Submit labels in Predictions or upload a labeled batch in Drift Intelligence."
            />
          ) : (
            <PlotlyChart data={perfTraces} height={280} />
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Error / Degradation Delta Trend</h2>
              <p className="card-subtitle">Gap between validation baseline and current performance</p>
            </div>
          </div>
          {labeledRecords.length === 0 ? (
            <EmptyState
              title="Error delta unavailable"
              description="Labeled performance evaluations populate baseline delta bars."
            />
          ) : (
            <PlotlyChart data={errorTrendTrace} layout={{ showlegend: false }} height={280} />
          )}
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Production Prediction Distribution</h2>
            <p className="card-subtitle">Histogram of predicted outputs across recent inference traffic</p>
          </div>
        </div>
        {predDistKeys.length === 0 ? (
          <EmptyState title="No predictions recorded" description="Submit predictions to inspect output distribution." />
        ) : (
          <PlotlyChart
            data={[
              {
                x: predDistKeys,
                y: predDistKeys.map((k) => predCounts[k]),
                type: "bar",
                marker: { color: "#7c3aed" },
              },
            ]}
            layout={{ showlegend: false, xaxis: { title: "Predicted Value / Class" }, yaxis: { title: "Count" } }}
            height={250}
          />
        )}
      </div>
    </PageStateGate>
  );
}
