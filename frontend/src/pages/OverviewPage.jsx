import React, { useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  ArrowRight,
  Bot,
  Boxes,
  CheckCircle2,
  Cpu,
  Database,
  FlaskConical,
  RefreshCw,
  Rocket,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import { apiClient, extractApiError } from "../api/client";
import MetricCard from "../components/MetricCard";
import PlotlyChart from "../components/PlotlyChart";
import StatusBadge from "../components/StatusBadge";
import { EmptyState, PageStateGate } from "../components/StateBoundary";
import { useApp } from "../context/AppContext";
import { useLiveQuery } from "../hooks/useLiveQuery";

export default function OverviewPage() {
  const { backendHealth, currentUser, setLiveUnreadAlerts, showToast } = useApp();
  const [selectedHealthVersionId, setSelectedHealthVersionId] = useState("");

  const { data: liveData, loading, error, reload } = useLiveQuery(async () => {
    const [
      overviewResp,
      alertsResp,
      retrainResp,
      driftResp,
      healthResp,
      watchdogResp,
      predsResp,
      depsResp,
    ] = await Promise.all([
      apiClient.get("/monitoring/overview"),
      apiClient.get("/alerts?limit=50"),
      apiClient.get("/retraining?limit=50"),
      apiClient.get("/monitoring/drift/reports?limit=25"),
      apiClient.get("/monitoring/health-scores"),
      apiClient.get("/watchdog/history?limit=15").catch(() => ({ data: [] })),
      apiClient.get("/predictions?limit=200").catch(() => ({ data: [] })),
      apiClient.get("/deployments?limit=20").catch(() => ({ data: [] })),
    ]);

    const alerts = alertsResp.data || [];
    setLiveUnreadAlerts(alerts.filter((a) => a.resolution_status === "OPEN").length);

    return {
      overview: overviewResp.data,
      alerts,
      retraining: retrainResp.data || [],
      driftReports: driftResp.data || [],
      healthScores: healthResp.data || [],
      watchdogHistory: watchdogResp.data || [],
      predictions: predsResp.data || [],
      deployments: depsResp.data || [],
    };
  });

  const kpis = liveData?.overview?.kpis || {
    total_models: 0,
    deployed_models: 0,
    attention_required: 0,
    drift_events: 0,
    retraining_activities: 0,
    datasets: 0,
    predictions: 0,
    unacknowledged_alerts: 0,
  };
  const healthRows = liveData?.overview?.health_overview || [];
  const trendPoints = liveData?.overview?.performance_trends || [];
  const alerts = liveData?.alerts || [];
  const openAlerts = alerts.filter((a) => a.resolution_status === "OPEN");
  const retraining = liveData?.retraining || [];
  const driftReports = liveData?.driftReports || [];
  const healthScores = liveData?.healthScores || [];
  const watchdogHistory = liveData?.watchdogHistory || [];
  const predictions = liveData?.predictions || [];
  const deployments = liveData?.deployments || [];

  const latestWatchdog = watchdogHistory[0] || null;
  const activeHealth =
    healthScores.find((h) => String(h.model_version_id) === String(selectedHealthVersionId)) ||
    healthScores[0] ||
    null;

  const platformStatus =
    backendHealth.status === "offline"
      ? { label: "Engine Offline", tone: "badge-danger" }
      : kpis.attention_required > 0 || openAlerts.some((a) => a.severity === "CRITICAL")
        ? { label: "Attention Required", tone: "badge-warning" }
        : kpis.deployed_models > 0
          ? { label: "Autonomous Operations Healthy", tone: "badge-success" }
          : { label: "Standby · Ready for Models", tone: "badge-info" };

  const handleResolveAlert = async (alertId) => {
    try {
      await apiClient.post(`/alerts/${alertId}/resolve`, {
        resolution_notes: "Resolved from Command Center",
      });
      showToast(`Incident #${alertId} marked as RESOLVED.`, "success");
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Failed to resolve incident."), "warning");
    }
  };

  // 1. Model Performance Trends (labeled records only)
  const labeledTrends = trendPoints.filter((p) => p.live_metric_value !== null);
  const perfTraces = [
    {
      x: labeledTrends.map((p) => new Date(p.timestamp).toLocaleTimeString()),
      y: labeledTrends.map((p) => p.live_metric_value),
      type: "scatter",
      mode: "lines+markers",
      name: "Live Metric",
      line: { color: "#3b82f6", width: 2.5 },
    },
    {
      x: labeledTrends.map((p) => new Date(p.timestamp).toLocaleTimeString()),
      y: labeledTrends.map((p) => p.baseline_metric_value),
      type: "scatter",
      mode: "lines",
      name: "Baseline",
      line: { color: "#10b981", dash: "dash", width: 1.8 },
    },
  ];

  // 2. Data Drift Trends (PSI over checks)
  const orderedDrift = [...driftReports].reverse();
  const driftTraces = [
    {
      x: orderedDrift.map((r) => new Date(r.created_at).toLocaleTimeString()),
      y: orderedDrift.map((r) => r.max_psi),
      type: "scatter",
      mode: "lines+markers",
      fill: "tozeroy",
      fillcolor: "rgba(124, 58, 237, 0.14)",
      name: "Max Feature PSI",
      line: { color: "#7c3aed", width: 2.5 },
    },
    {
      x: orderedDrift.map((r) => new Date(r.created_at).toLocaleTimeString()),
      y: orderedDrift.map(() => 0.25),
      type: "scatter",
      mode: "lines",
      name: "Critical (0.25)",
      line: { color: "#f43f5e", dash: "dot", width: 1.5 },
    },
  ];

  // 3. Prediction Activity (grouped by hour/minute bucket from actual predictions)
  const predBuckets = {};
  predictions.forEach((p) => {
    const dt = new Date(p.created_at);
    const key = `${dt.toLocaleDateString()} ${String(dt.getHours()).padStart(2, "0")}:00`;
    predBuckets[key] = (predBuckets[key] || 0) + 1;
  });
  const predKeys = Object.keys(predBuckets).slice(-12);

  // 4. Retraining Activity breakdown
  const retrainCounts = retraining.reduce((acc, run) => {
    const key = run.promoted ? "PROMOTED" : run.status || "OTHER";
    acc[key] = (acc[key] || 0) + 1;
    return acc;
  }, {});
  const retrainKeys = Object.keys(retrainCounts);

  // Unified Operational Activity Timeline
  const timelineEvents = [
    ...watchdogHistory.slice(0, 6).map((w) => ({
      id: `wd-${w.id}`,
      ts: new Date(w.executed_at).getTime(),
      timeLabel: new Date(w.executed_at).toLocaleString(),
      source: "Cloud Watchdog",
      title: `${w.model_name || "System"} · ${w.action_taken}`,
      badge: w.health_status,
      detail: w.max_psi !== null && w.max_psi !== undefined ? `Max PSI ${Number(w.max_psi).toFixed(3)}` : `${w.samples_checked} samples`,
    })),
    ...retraining.slice(0, 5).map((r) => ({
      id: `ret-${r.id}`,
      ts: new Date(r.started_at).getTime(),
      timeLabel: new Date(r.started_at).toLocaleString(),
      source: "Retraining Gate",
      title: `Job #${r.id} · ${r.trigger_reason}`,
      badge: r.promoted ? "Promoted" : r.status,
      detail: `Champion v#${r.champion_version_id}${r.challenger_version_id ? ` vs Challenger v#${r.challenger_version_id}` : ""}`,
    })),
    ...deployments.slice(0, 5).map((d) => ({
      id: `dep-${d.id}`,
      ts: new Date(d.deployed_at).getTime(),
      timeLabel: new Date(d.deployed_at).toLocaleString(),
      source: "Deployment",
      title: `Version #${d.model_version_id} ${d.is_active ? "Active in Production" : "Historical Release"}`,
      badge: d.is_active ? "Deployed" : "Archived",
      detail: d.notes || "Production release",
    })),
    ...alerts.slice(0, 5).map((a) => ({
      id: `al-${a.id}`,
      ts: new Date(a.created_at).getTime(),
      timeLabel: new Date(a.created_at).toLocaleString(),
      source: "Incident",
      title: a.title,
      badge: a.severity,
      detail: `${a.alert_type} · ${a.resolution_status}`,
    })),
  ]
    .sort((a, b) => b.ts - a.ts)
    .slice(0, 10);

  const lifecycleStages = [
    {
      step: "01",
      title: "Dataset",
      metric: `${kpis.datasets ?? 0} uploaded`,
      detail: "Schema, missingness & splits",
      to: "/datasets",
      icon: Database,
      active: (kpis.datasets ?? 0) > 0,
    },
    {
      step: "02",
      title: "Training",
      metric: `${kpis.total_models} versions`,
      detail: "Scikit-learn pipelines",
      to: "/training",
      icon: Cpu,
      active: kpis.total_models > 0,
    },
    {
      step: "03",
      title: "Evaluation",
      metric: `${healthRows.length} scored`,
      detail: "Validation & Champion gate",
      to: "/evolution",
      icon: FlaskConical,
      active: healthRows.length > 0,
    },
    {
      step: "04",
      title: "Deployment",
      metric: `${kpis.deployed_models} live`,
      detail: "Joblib serving endpoint",
      to: "/deployments",
      icon: Rocket,
      active: kpis.deployed_models > 0,
    },
    {
      step: "05",
      title: "Monitoring",
      metric: `${kpis.drift_events} drift event(s)`,
      detail: "Evidently, PSI & Watchdog",
      to: "/drift",
      icon: Activity,
      active: driftReports.length > 0 || watchdogHistory.length > 0,
    },
    {
      step: "06",
      title: "Retraining",
      metric: `${kpis.retraining_activities} run(s)`,
      detail: "Self-healing promotion",
      to: "/retraining",
      icon: RefreshCw,
      active: kpis.retraining_activities > 0,
    },
  ];

  return (
    <PageStateGate
      sectionName="Command Center"
      liveLoading={loading}
      liveError={error}
      onRetryLive={reload}
      emptyTitle="Command Center awaiting initial telemetry"
      emptyDescription="Upload a dataset, train a model, and deploy it to initialize ModelGuard AI operations."
    >
      {/* 1. Executive Welcome & Platform Status Header */}
      <section className="hero-header" aria-label="Platform Command Status">
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap", marginBottom: 6 }}>
            <StatusBadge label={platformStatus.label} tone={platformStatus.tone} />
            {latestWatchdog && (
              <span className="mono" style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                Last Watchdog Tick: {new Date(latestWatchdog.executed_at).toLocaleTimeString()} ·{" "}
                {latestWatchdog.health_status}
              </span>
            )}
          </div>
          <h2 className="hero-title">
            {currentUser
              ? `Welcome back, ${currentUser.full_name}`
              : "ModelGuard AI Operations Command Center"}
          </h2>
          <p className="hero-sub">
            Continuous drift telemetry, label-strict performance evaluation, and autonomous Champion–Challenger self-correction.
          </p>
        </div>

        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <Link to="/training" className="btn btn-primary btn-sm">
            <Cpu size={14} /> Train Model
          </Link>
          <Link to="/import-model" className="btn btn-sm">
            <Boxes size={14} /> Import Model
          </Link>
          <Link to="/watchdog" className="btn btn-sm">
            <Bot size={14} /> Cloud Watchdog
          </Link>
          <Link to="/evolution" className="btn btn-sm">
            <FlaskConical size={14} /> Evolution Lab
          </Link>
        </div>
      </section>

      {/* 2. Core Operations KPI Strip */}
      <section className="grid-kpi" aria-label="Key Platform Metrics">
        <MetricCard
          label="Overall Model Health"
          value={activeHealth?.overall_score !== null && activeHealth?.overall_score !== undefined ? `${activeHealth.overall_score}/100` : "Unassessed"}
          footnote={activeHealth ? `${activeHealth.model_name} ${activeHealth.version_tag}` : "No scored models yet"}
          icon={CheckCircle2}
          tone={activeHealth?.overall_score >= 80 ? "success" : "warning"}
        />
        <MetricCard
          label="Active Models &amp; Deployments"
          value={`${kpis.deployed_models} / ${kpis.total_models}`}
          footnote={`Trained: ${kpis.trained_models ?? kpis.total_models} · Imported: ${kpis.imported_models ?? 0}`}
          icon={Rocket}
          tone="accent"
        />
        <MetricCard
          label="Drift &amp; Unexpected Data"
          value={driftReports[0]?.dataset_drift_detected ? "Drift Detected" : driftReports[0] ? "Stable" : "Pending"}
          footnote={
            driftReports[0]
              ? `Max PSI ${Number(driftReports[0].max_psi).toFixed(3)} · ${kpis.unexpected_events ?? 0} unexpected event(s)`
              : `${kpis.unexpected_events ?? 0} unexpected event(s)`
          }
          icon={Activity}
          tone={driftReports[0]?.dataset_drift_detected ? "danger" : "info"}
        />
        <MetricCard
          label="Open Incidents"
          value={openAlerts.length}
          footnote={`${kpis.attention_required} model(s) need attention`}
          icon={ShieldAlert}
          tone={openAlerts.length > 0 ? "danger" : "info"}
        />
        <MetricCard
          label="Retraining Activity"
          value={kpis.retraining_activities}
          footnote={`${kpis.predictions ?? predictions.length} predictions served`}
          icon={RefreshCw}
          tone="violet"
        />
      </section>

      {/* 3. Autonomous Model Lifecycle Pipeline */}
      <section className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">Autonomous Model Lifecycle Pipeline</h3>
            <p className="card-subtitle">
              Dataset → Training → Evaluation → Deployment → Monitoring → Retraining
            </p>
          </div>
          <Link to="/predictions" className="btn btn-sm">
            Live Inference <ArrowRight size={13} />
          </Link>
        </div>

        <div className="pipeline-track">
          {lifecycleStages.map((stage) => {
            const Icon = stage.icon;
            return (
              <Link
                key={stage.step}
                to={stage.to}
                className={`pipeline-node ${stage.active ? "active-node" : ""}`}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span className="pipeline-step-num">STAGE {stage.step}</span>
                  <Icon
                    size={15}
                    style={{ color: stage.active ? "var(--accent)" : "var(--text-muted)" }}
                  />
                </div>
                <div style={{ fontWeight: 700, fontSize: 13.5 }}>{stage.title}</div>
                <div className="mono" style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                  {stage.metric}
                </div>
                <div style={{ fontSize: 11, color: "var(--text-muted)" }}>{stage.detail}</div>
              </Link>
            );
          })}
        </div>
      </section>

      {/* 4. Prominent Model Health Overview & Factor Transparency */}
      <section className="grid-split-ops">
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Model Health Overview</h3>
              <p className="card-subtitle">
                Transparent factor scoring without fabricated unlabeled performance
              </p>
            </div>
            {healthScores.length > 0 && (
              <select
                className="select select-inline"
                value={activeHealth?.model_version_id || ""}
                onChange={(e) => setSelectedHealthVersionId(e.target.value)}
                aria-label="Inspect model health factors"
              >
                {healthScores.map((h) => (
                  <option key={h.model_version_id} value={h.model_version_id}>
                    {h.model_name} ({h.version_tag})
                  </option>
                ))}
              </select>
            )}
          </div>

          {!activeHealth ? (
            <EmptyState
              title="No registered models to score"
              description="Train and deploy a model to inspect Data Drift, Performance, Data Quality, and Availability factors."
            />
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
              <div
                className="sub-surface"
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  flexWrap: "wrap",
                  gap: 10,
                }}
              >
                <div>
                  <div style={{ fontWeight: 700, fontSize: 15 }}>
                    {activeHealth.model_name}{" "}
                    <span className="mono" style={{ color: "var(--text-muted)" }}>
                      {activeHealth.version_tag}
                    </span>
                  </div>
                  <div style={{ fontSize: 11.5, color: "var(--text-muted)", marginTop: 2 }}>
                    {activeHealth.methodology}
                  </div>
                </div>
                <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                  <StatusBadge
                    label={
                      activeHealth.overall_score !== null
                        ? `${activeHealth.overall_score}/100`
                        : "Unassessed"
                    }
                    tone={
                      activeHealth.overall_score === null
                        ? "badge-neutral"
                        : activeHealth.overall_score >= 80
                          ? "badge-success"
                          : activeHealth.overall_score >= 60
                            ? "badge-warning"
                            : "badge-danger"
                    }
                  />
                  {!activeHealth.performance_assessed && (
                    <StatusBadge label="Perf Pending Labels" tone="badge-warning" />
                  )}
                </div>
              </div>

              <div className="grid-2" style={{ gap: 10 }}>
                {activeHealth.factors.map((factor) => (
                  <div key={factor.name} className="panel-elevated" style={{ display: "grid", gap: 5 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <span style={{ fontWeight: 600, fontSize: 12.5 }}>{factor.name}</span>
                      <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                        {Math.round(factor.weight * 100)}% wt
                      </span>
                    </div>
                    <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                      <span className="mono" style={{ fontSize: 18, fontWeight: 700 }}>
                        {factor.available && factor.score !== null ? `${factor.score}/100` : "Unavailable"}
                      </span>
                      <StatusBadge label={factor.status} />
                    </div>
                    <div style={{ fontSize: 11.5, color: "var(--text-muted)" }}>{factor.detail}</div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Recent Model Updates &amp; Deployment Status</h3>
              <p className="card-subtitle">All model versions sorted newest first</p>
            </div>
            <Link to="/registry" className="btn btn-sm">
              <Boxes size={13} /> Registry
            </Link>
          </div>
          {healthRows.length === 0 ? (
            <EmptyState
              title="Fleet registry is empty"
              description="Trained models and their live health snapshots appear here."
            />
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Status</th>
                    <th>Health</th>
                    <th>Max PSI</th>
                    <th>Metric</th>
                  </tr>
                </thead>
                <tbody>
                  {healthRows.slice(0, 7).map((row) => (
                    <tr
                      key={row.id}
                      onClick={() => setSelectedHealthVersionId(String(row.id))}
                      className={
                        String(activeHealth?.model_version_id) === String(row.id) ? "selected-row" : ""
                      }
                      style={{ cursor: "pointer" }}
                    >
                      <td>
                        <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                          <span style={{ fontWeight: 600 }}>{row.model_name}</span>
                          {row.origin === "IMPORTED" && <StatusBadge label="IMPORTED" />}
                        </div>
                        <div className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                          {row.version_tag} · {row.task_type}
                        </div>
                      </td>
                      <td>
                        <StatusBadge label={row.status} />
                      </td>
                      <td className="mono">
                        {row.health_score !== null && row.health_score !== undefined
                          ? `${row.health_score}/100`
                          : "N/A"}
                      </td>
                      <td className="mono">{Number(row.max_psi || 0).toFixed(3)}</td>
                      <td className="mono">
                        {row.live_metric_value !== null && row.live_metric_value !== undefined
                          ? `${Number(row.live_metric_value).toFixed(3)} (live)`
                          : row.primary_metric_value !== null && row.primary_metric_value !== undefined
                            ? `${Number(row.primary_metric_value).toFixed(3)} (val)`
                            : "Not provided"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </section>

      {/* 5. Four Real-Data Interactive Telemetry Charts */}
      <section className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Model Performance Trends</h3>
              <p className="card-subtitle">Live labeled metric vs validation baseline</p>
            </div>
            <Link to="/performance" className="btn btn-sm">
              Analytics <ArrowRight size={13} />
            </Link>
          </div>
          {labeledTrends.length === 0 ? (
            <EmptyState
              title="Awaiting labeled performance telemetry"
              description="Supply ground-truth feedback or labeled batches to track live accuracy/F1/R² trends."
            />
          ) : (
            <PlotlyChart data={perfTraces} height={255} />
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Data Drift Trends (Max PSI)</h3>
              <p className="card-subtitle">Population Stability Index across drift audits</p>
            </div>
            <Link to="/drift" className="btn btn-sm">
              Drift Studio <ArrowRight size={13} />
            </Link>
          </div>
          {orderedDrift.length === 0 ? (
            <EmptyState
              title="No drift telemetry recorded"
              description="Ingest incoming data and trigger drift analysis or Watchdog."
            />
          ) : (
            <PlotlyChart data={driftTraces} layout={{ yaxis: { title: "PSI" } }} height={255} />
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Prediction Activity</h3>
              <p className="card-subtitle">Inference volume grouped by time window</p>
            </div>
            <Link to="/predictions" className="btn btn-sm">
              Predict <ArrowRight size={13} />
            </Link>
          </div>
          {predKeys.length === 0 ? (
            <EmptyState
              title="No prediction traffic logged"
              description="Submit single or batch inference requests to track serving throughput."
            />
          ) : (
            <PlotlyChart
              data={[
                {
                  x: predKeys,
                  y: predKeys.map((k) => predBuckets[k]),
                  type: "bar",
                  name: "Predictions",
                  marker: { color: "#3b82f6" },
                },
              ]}
              layout={{ showlegend: false, yaxis: { title: "Requests" } }}
              height={240}
            />
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Retraining &amp; Gate Activity</h3>
              <p className="card-subtitle">Champion–Challenger self-correction outcomes</p>
            </div>
            <Link to="/evolution" className="btn btn-sm">
              Evolution Lab <ArrowRight size={13} />
            </Link>
          </div>
          {retrainKeys.length === 0 ? (
            <EmptyState
              title="No retraining activity yet"
              description="Self-correction events appear when Watchdog or operators trigger retraining."
            />
          ) : (
            <PlotlyChart
              data={[
                {
                  x: retrainKeys,
                  y: retrainKeys.map((k) => retrainCounts[k]),
                  type: "bar",
                  marker: {
                    color: retrainKeys.map((k) =>
                      k === "PROMOTED" ? "#10b981" : k === "REJECTED" ? "#f43f5e" : "#f59e0b"
                    ),
                  },
                },
              ]}
              layout={{ showlegend: false, yaxis: { title: "Runs" } }}
              height={240}
            />
          )}
        </div>
      </section>

      {/* 6. Operational Activity Timeline & Open Incidents */}
      <section className="grid-split-ops">
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Operational Activity Timeline</h3>
              <p className="card-subtitle">Live audit stream across Watchdog, deployments, and incidents</p>
            </div>
            <Link to="/watchdog" className="btn btn-sm">
              Watchdog Center <ArrowRight size={13} />
            </Link>
          </div>
          {timelineEvents.length === 0 ? (
            <EmptyState
              title="No operational events logged"
              description="ModelGuard AI records every deployment, Watchdog check, retraining gate, and alert here."
            />
          ) : (
            <div className="timeline">
              {timelineEvents.map((ev) => (
                <div key={ev.id} className="timeline-item" style={{ cursor: "default" }}>
                  <div style={{ flex: 1, minWidth: 0 }}>
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        gap: 8,
                        flexWrap: "wrap",
                        marginBottom: 4,
                      }}
                    >
                      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        <span className="badge badge-neutral">{ev.source}</span>
                        <StatusBadge label={ev.badge} />
                      </div>
                      <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                        {ev.timeLabel}
                      </span>
                    </div>
                    <div style={{ fontWeight: 600, fontSize: 13 }}>{ev.title}</div>
                    <div className="mono" style={{ fontSize: 11.5, color: "var(--text-muted)", marginTop: 2 }}>
                      {ev.detail}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Active Incidents</h3>
              <p className="card-subtitle">Unresolved operational alerts requiring review</p>
            </div>
            <Link to="/alerts" className="btn btn-sm">
              Incident Center <ArrowRight size={13} />
            </Link>
          </div>
          {openAlerts.length === 0 ? (
            <div className="sub-surface" style={{ display: "flex", alignItems: "center", gap: 10 }}>
              <CheckCircle2 size={18} style={{ color: "var(--success)" }} />
              <span>All operational incidents are resolved.</span>
            </div>
          ) : (
            <div className="timeline">
              {openAlerts.slice(0, 5).map((alert) => (
                <div key={alert.id} className="timeline-item" style={{ cursor: "default" }}>
                  <div style={{ flex: 1 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", gap: 8, marginBottom: 4 }}>
                      <div style={{ display: "flex", gap: 6 }}>
                        <StatusBadge label={alert.severity} />
                        <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                          {alert.alert_type}
                        </span>
                      </div>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => handleResolveAlert(alert.id)}
                      >
                        Resolve
                      </button>
                    </div>
                    <div style={{ fontWeight: 600, fontSize: 13 }}>{alert.title}</div>
                    <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 2 }}>
                      {alert.message}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </section>
    </PageStateGate>
  );
}
