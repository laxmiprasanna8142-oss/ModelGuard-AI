import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Bot,
  CheckCircle2,
  Clock,
  Cpu,
  Database,
  Play,
  RefreshCw,
  Save,
  ShieldCheck,
} from "lucide-react";
import { apiClient, extractApiError } from "../api/client";
import MetricCard from "../components/MetricCard";
import StatusBadge from "../components/StatusBadge";
import { EmptyState, PageStateGate } from "../components/StateBoundary";
import { useApp } from "../context/AppContext";
import { useLiveQuery } from "../hooks/useLiveQuery";

const DEFAULT_RULES = [
  { status: "Healthy", rule: "No drift, normal quality, 0 prediction errors, performance OK." },
  { status: "Warning", rule: "Moderate PSI, missing rate increase, or minor prediction errors." },
  { status: "Drift Detected", rule: "Critical PSI or drift-share threshold breached." },
  { status: "Performance Degraded", rule: "Labeled live metric dropped below baseline floor." },
  { status: "Retraining Required", rule: "Trigger breached while auto-retrain is paused or cooling down." },
  { status: "Retraining in Progress", rule: "Per-model retraining lock currently executing." },
  { status: "Recovery Verified", rule: "Metrics returned to healthy levels after prior incident." },
  { status: "Monitoring Failed", rule: "Execution error logged; other models continue being monitored." },
];

export default function WatchdogPage() {
  const { showToast } = useApp();
  const [running, setRunning] = useState(false);
  const [saving, setSaving] = useState(false);
  const [selectedStageId, setSelectedStageId] = useState("availability");

  const { data, loading, error, reload } = useLiveQuery(async () => {
    const [statusResp, historyResp, activeDepsResp, jobsResp] = await Promise.all([
      apiClient.get("/watchdog/status"),
      apiClient.get("/watchdog/history?limit=40"),
      apiClient.get("/deployments/detailed?active_only=true").catch(() => ({ data: [] })),
      apiClient.get("/watchdog/jobs").catch(() => ({ data: null })),
    ]);
    return {
      status: statusResp.data,
      history: historyResp.data || [],
      activeDeployments: activeDepsResp.data || [],
      jobs: jobsResp.data,
    };
  });

  const [cfgForm, setCfgForm] = useState({
    enabled: true,
    interval_seconds: 60,
    min_incoming_records: 10,
    allow_auto_retrain: true,
    retraining_approval_mode: "auto",
    min_drifted_features_for_retrain: 2,
    auto_rollback_on_failure: true,
    psi_warning_threshold: 0.1,
    psi_critical_threshold: 0.25,
    drift_share_threshold: 0.3,
    performance_drop_threshold: 0.05,
    missing_rate_warning_threshold: 0.05,
    cooldown_minutes: 15,
    min_improvement_delta: 0.0,
  });

  useEffect(() => {
    if (!data?.status) return;
    const s = data.status;
    setCfgForm({
      enabled: s.enabled,
      interval_seconds: s.interval_seconds,
      min_incoming_records: s.min_incoming_records,
      allow_auto_retrain: s.allow_auto_retrain,
      retraining_approval_mode: s.retraining_approval_mode || "auto",
      min_drifted_features_for_retrain: s.min_drifted_features_for_retrain ?? 2,
      auto_rollback_on_failure: s.auto_rollback_on_failure !== false,
      psi_warning_threshold: s.psi_warning_threshold,
      psi_critical_threshold: s.psi_critical_threshold,
      drift_share_threshold: s.drift_share_threshold,
      performance_drop_threshold: s.performance_drop_threshold,
      missing_rate_warning_threshold: s.missing_rate_warning_threshold,
      cooldown_minutes: s.cooldown_minutes,
      min_improvement_delta: s.min_improvement_delta,
    });
  }, [data?.status]);

  const status = data?.status || cfgForm;
  const rules = data?.status?.health_status_rules || DEFAULT_RULES;
  const ticks = data?.history || [];
  const activeDeployments = data?.activeDeployments || [];
  const latestTick = ticks[0] || null;

  const failedChecksCount = ticks.filter(
    (t) => t.health_status === "Monitoring Failed" || Boolean(t.error_message)
  ).length;
  const correctiveActionsCount = ticks.filter(
    (t) =>
      t.action_taken &&
      !t.action_taken.includes("No Action") &&
      !t.action_taken.includes("Idle") &&
      !t.action_taken.includes("Skipped")
  ).length;

  const handleRunNow = async () => {
    setRunning(true);
    try {
      const resp = await apiClient.post("/watchdog/run-now");
      showToast(
        `Watchdog cycle finished: ${resp.data.health_status} — ${resp.data.action_taken}`,
        resp.data.health_status === "Monitoring Failed" ? "warning" : "success"
      );
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Watchdog execution failed."), "warning");
    } finally {
      setRunning(false);
    }
  };

  const handleSaveConfig = async (e) => {
    e.preventDefault();
    setSaving(true);
    try {
      await apiClient.put("/watchdog/config", {
        ...cfgForm,
        interval_seconds: Number(cfgForm.interval_seconds),
        min_incoming_records: Number(cfgForm.min_incoming_records),
        min_drifted_features_for_retrain: Number(cfgForm.min_drifted_features_for_retrain),
        psi_warning_threshold: Number(cfgForm.psi_warning_threshold),
        psi_critical_threshold: Number(cfgForm.psi_critical_threshold),
        drift_share_threshold: Number(cfgForm.drift_share_threshold),
        performance_drop_threshold: Number(cfgForm.performance_drop_threshold),
        missing_rate_warning_threshold: Number(cfgForm.missing_rate_warning_threshold),
        cooldown_minutes: Number(cfgForm.cooldown_minutes),
        min_improvement_delta: Number(cfgForm.min_improvement_delta),
      });
      showToast("Cloud Watchdog configuration saved and APScheduler updated.", "success");
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Failed to update configuration."), "warning");
    } finally {
      setSaving(false);
    }
  };

  // Build deterministic 6-stage workflow directly from latest Watchdog tick & deployments
  const workflowStages = [
    {
      id: "availability",
      step: "01",
      title: "Model Availability",
      icon: Cpu,
      status: !latestTick
        ? "Pending"
        : latestTick.error_message && latestTick.health_status === "Monitoring Failed"
          ? "Monitoring Failed"
          : activeDeployments.length > 0
            ? "Healthy"
            : "Idle",
      summary: latestTick
        ? `${activeDeployments.length} active deployment(s); last checked ${latestTick.model_name || "System"}`
        : "Awaiting first Watchdog execution",
      detail: `Checked Joblib serving bundles for active deployments in ${Number(latestTick?.execution_duration_ms || 0).toFixed(1)} ms.`,
    },
    {
      id: "quality",
      step: "02",
      title: "Data Quality Check",
      icon: Database,
      status: !latestTick
        ? "Pending"
        : latestTick.samples_checked > 0
          ? "Healthy"
          : "Waiting Samples",
      summary: latestTick
        ? `${latestTick.samples_checked} sample(s) inspected (min ${status.min_incoming_records})`
        : "Minimum sample gate check",
      detail: `Threshold requires >= ${status.min_incoming_records} incoming rows; missing rate warning at ${(Number(status.missing_rate_warning_threshold) * 100).toFixed(1)}%.`,
    },
    {
      id: "drift",
      step: "03",
      title: "Drift Analysis",
      icon: Activity,
      status: !latestTick
        ? "Pending"
        : latestTick.drift_detected
          ? "Drift Detected"
          : "Healthy",
      summary: latestTick
        ? `Max PSI ${Number(latestTick.max_psi || 0).toFixed(3)} (limit ${Number(status.psi_critical_threshold).toFixed(2)})`
        : "Evidently + PSI test",
      detail: latestTick?.detected_issues?.length
        ? `Issues detected: ${latestTick.detected_issues.join("; ")}`
        : "Feature distributions evaluated via Evidently + adaptive PSI.",
    },
    {
      id: "performance",
      step: "04",
      title: "Performance Eval",
      icon: ShieldCheck,
      status: !latestTick
        ? "Pending"
        : latestTick.performance_results?.status === "AVAILABLE"
          ? latestTick.performance_results?.degraded
            ? "Performance Degraded"
            : "Healthy"
          : "Pending Labels",
      summary:
        latestTick?.performance_results?.status === "AVAILABLE"
          ? `Live ${latestTick.performance_results.live_metric?.toFixed(3)} vs ${latestTick.performance_results.baseline_metric?.toFixed(3)}`
          : "Requires >= 5 ground-truth labels",
      detail:
        latestTick?.performance_results?.status === "AVAILABLE"
          ? `Evaluated on labeled outcomes with max drop limit ${status.performance_drop_threshold}.`
          : "Performance evaluation skipped until ground-truth labels are attached.",
    },
    {
      id: "retrain",
      step: "05",
      title: "Retraining Decision",
      icon: RefreshCw,
      status: !latestTick
        ? "Pending"
        : latestTick.action_taken?.includes("Retrain")
          ? "COMPLETED"
          : status.allow_auto_retrain
            ? "Armed"
            : "Manual Only",
      summary: latestTick?.action_taken || "Policy gate ready",
      detail: `Auto-retrain=${status.allow_auto_retrain ? "ON" : "OFF"}, min drifted features=${status.min_drifted_features_for_retrain}, mode=${status.retraining_approval_mode}.`,
    },
    {
      id: "recovery",
      step: "06",
      title: "Recovery Verification",
      icon: CheckCircle2,
      status: !latestTick
        ? "Pending"
        : latestTick.health_status,
      summary: latestTick ? latestTick.health_status : "Not executed",
      detail: latestTick?.error_message
        ? `Error logged: ${latestTick.error_message}`
        : "Verifies Champion–Challenger health and triggers rollback if post-swap failures occur.",
    },
  ];

  const activeStage = workflowStages.find((s) => s.id === selectedStageId) || workflowStages[0];

  return (
    <PageStateGate
      sectionName="Autonomous Cloud Watchdog"
      liveLoading={loading}
      liveError={error}
      onRetryLive={reload}
      emptyTitle="Cloud Watchdog idle"
      emptyDescription="Deploy a model and run or enable the APScheduler Watchdog service."
    >
      {/* Top Operations Telemetry */}
      <div className="grid-kpi">
        <MetricCard
          label="Monitoring Schedule"
          value={status.scheduler_running && status.enabled ? "Active" : "Paused"}
          footnote={`APScheduler interval: ${status.interval_seconds}s`}
          icon={Bot}
          tone={status.enabled ? "success" : "warning"}
        />
        <MetricCard
          label="Active Monitoring Jobs"
          value={activeDeployments.length}
          footnote="Deployed production endpoints"
          icon={ShieldCheck}
          tone="accent"
        />
        <MetricCard
          label="Corrective Actions"
          value={correctiveActionsCount}
          footnote={`${ticks.length} total cycle ticks`}
          icon={RefreshCw}
          tone="violet"
        />
        <MetricCard
          label="Failed Checks"
          value={failedChecksCount}
          footnote="Isolated cycle errors"
          icon={AlertTriangle}
          tone={failedChecksCount > 0 ? "danger" : "info"}
        />
      </div>

      {/* Interactive 6-Stage Autonomous Monitoring Workflow */}
      <section className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Autonomous Watchdog Execution Pipeline</h2>
            <p className="card-subtitle">
              Reflects live state from the latest Watchdog execution ({latestTick ? new Date(latestTick.executed_at).toLocaleString() : "not yet run"})
            </p>
          </div>
          <button type="button" className="btn btn-primary btn-sm" onClick={handleRunNow} disabled={running}>
            <Play size={13} /> {running ? "Executing Cycle..." : "Run Watchdog Now"}
          </button>
        </div>

        <div className="pipeline-track">
          {workflowStages.map((stage) => {
            const Icon = stage.icon;
            const isSelected = stage.id === activeStage.id;
            return (
              <div
                key={stage.id}
                role="button"
                tabIndex={0}
                onClick={() => setSelectedStageId(stage.id)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") setSelectedStageId(stage.id);
                }}
                className={`pipeline-node ${isSelected ? "active-node" : ""}`}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span className="pipeline-step-num">STEP {stage.step}</span>
                  <Icon size={14} style={{ color: isSelected ? "var(--accent)" : "var(--text-muted)" }} />
                </div>
                <div style={{ fontWeight: 700, fontSize: 13 }}>{stage.title}</div>
                <StatusBadge label={stage.status} />
                <div style={{ fontSize: 11.5, color: "var(--text-muted)" }}>{stage.summary}</div>
              </div>
            );
          })}
        </div>

        <div className="sub-surface" style={{ marginTop: 12, display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <div>
            <strong className="mono">
              [{activeStage.step}] {activeStage.title}:
            </strong>{" "}
            <span style={{ color: "var(--text-secondary)" }}>{activeStage.detail}</span>
          </div>
          <StatusBadge label={activeStage.status} />
        </div>
      </section>

      {/* Schedule & Threshold Controls + Rules */}
      <div className="grid-split-ops">
        <form className="card" onSubmit={handleSaveConfig}>
          <div className="card-header">
            <div>
              <h2 className="card-title">Watchdog Schedule &amp; Trigger Policies</h2>
              <p className="card-subtitle">Live APScheduler configuration persisted in database</p>
            </div>
            <button type="submit" className="btn btn-primary btn-sm" disabled={saving}>
              <Save size={13} /> {saving ? "Saving..." : "Save Config"}
            </button>
          </div>

          <div className="grid-2" style={{ gap: 12 }}>
            <div>
              <label className="field-label" htmlFor="w-enabled">Scheduler State</label>
              <select
                id="w-enabled"
                className="select"
                value={String(cfgForm.enabled)}
                onChange={(e) => setCfgForm({ ...cfgForm, enabled: e.target.value === "true" })}
              >
                <option value="true">Enabled (Running)</option>
                <option value="false">Paused</option>
              </select>
            </div>
            <div>
              <label className="field-label" htmlFor="w-interval">Interval (seconds)</label>
              <input
                id="w-interval"
                className="input"
                type="number"
                min="1"
                max="3600"
                value={cfgForm.interval_seconds}
                onChange={(e) => setCfgForm({ ...cfgForm, interval_seconds: e.target.value })}
              />
            </div>
            <div>
              <label className="field-label" htmlFor="w-min-rec">Min Incoming Records</label>
              <input
                id="w-min-rec"
                className="input"
                type="number"
                min="5"
                max="1000"
                value={cfgForm.min_incoming_records}
                onChange={(e) => setCfgForm({ ...cfgForm, min_incoming_records: e.target.value })}
              />
            </div>
            <div>
              <label className="field-label" htmlFor="w-retrain">Auto-Retraining Policy</label>
              <select
                id="w-retrain"
                className="select"
                value={String(cfgForm.allow_auto_retrain)}
                onChange={(e) => setCfgForm({ ...cfgForm, allow_auto_retrain: e.target.value === "true" })}
              >
                <option value="true">Allowed (Self-Correcting)</option>
                <option value="false">Disabled (Alert Only)</option>
              </select>
            </div>
            <div>
              <label className="field-label" htmlFor="w-psi-crit">Critical PSI Threshold</label>
              <input
                id="w-psi-crit"
                className="input"
                type="number"
                step="0.01"
                min="0.05"
                max="5"
                value={cfgForm.psi_critical_threshold}
                onChange={(e) => setCfgForm({ ...cfgForm, psi_critical_threshold: e.target.value })}
              />
            </div>
            <div>
              <label className="field-label" htmlFor="w-perf-drop">Max Performance Drop</label>
              <input
                id="w-perf-drop"
                className="input"
                type="number"
                step="0.01"
                min="0.01"
                max="0.9"
                value={cfgForm.performance_drop_threshold}
                onChange={(e) => setCfgForm({ ...cfgForm, performance_drop_threshold: e.target.value })}
              />
            </div>
          </div>
        </form>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Deterministic Health State Rules</h2>
              <p className="card-subtitle">Status assignment logic across every inspection tick</p>
            </div>
            <Clock size={16} style={{ color: "var(--accent)" }} />
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {rules.map((item) => (
              <div
                key={item.status}
                className="sub-surface"
                style={{ display: "flex", alignItems: "center", gap: 10, padding: "8px 11px" }}
              >
                <StatusBadge label={item.status} />
                <span style={{ fontSize: 12, color: "var(--text-secondary)" }}>{item.rule}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Background Task Management */}
      {data?.jobs && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Background Task Management</h2>
              <p className="card-subtitle">
                Live APScheduler tasks alongside recent training and retraining execution queues
              </p>
            </div>
            <StatusBadge
              label={data.jobs.scheduler_running ? "SCHEDULER RUNNING" : "SCHEDULER PAUSED"}
              tone={data.jobs.scheduler_running ? "badge-success" : "badge-warning"}
            />
          </div>

          <div className="grid-2" style={{ gap: 14 }}>
            <div className="panel-elevated">
              <div className="field-label">Scheduled Watchdog Tasks ({data.jobs.scheduled_jobs?.length || 0})</div>
              {(data.jobs.scheduled_jobs || []).length === 0 ? (
                <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
                  No APScheduler job registered (enable Watchdog above).
                </div>
              ) : (
                data.jobs.scheduled_jobs.map((sj) => (
                  <div key={sj.id} className="sub-surface" style={{ marginTop: 6, fontSize: 12 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <strong className="mono">{sj.id}</strong>
                      <StatusBadge label={sj.state} tone={sj.state === "SCHEDULED" ? "badge-success" : "badge-warning"} />
                    </div>
                    <div className="mono" style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 3 }}>
                      Trigger: {sj.trigger} · Next run: {sj.next_run_time ? new Date(sj.next_run_time).toLocaleString() : "Paused"}
                    </div>
                  </div>
                ))
              )}
            </div>

            <div className="panel-elevated">
              <div className="field-label">Recent Training &amp; Retraining Jobs</div>
              <div style={{ display: "flex", flexDirection: "column", gap: 6, maxHeight: 170, overflowY: "auto" }}>
                {[...(data.jobs.retraining_jobs || []), ...(data.jobs.training_jobs || [])]
                  .sort((a, b) => new Date(b.created_at) - new Date(a.created_at))
                  .slice(0, 6)
                  .map((j) => (
                    <div
                      key={`${j.job_type}-${j.id}`}
                      className="sub-surface"
                      style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, padding: "6px 10px" }}
                    >
                      <div style={{ minWidth: 0 }}>
                        <span className="badge badge-neutral" style={{ marginRight: 6 }}>{j.job_type}</span>
                        <span style={{ fontSize: 12, fontWeight: 600 }}>{j.name}</span>
                      </div>
                      <StatusBadge label={j.status} />
                    </div>
                  ))}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Watchdog Execution History */}
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Watchdog Execution History</h2>
            <p className="card-subtitle">
              Full cycle audit log across all active deployments
            </p>
          </div>
        </div>
        {ticks.length === 0 ? (
          <EmptyState
            title="No Watchdog inspections recorded"
            description="Click Run Watchdog Now above to inspect deployed models immediately."
          />
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Tick</th>
                  <th>Timestamp</th>
                  <th>Duration</th>
                  <th>Model Checked</th>
                  <th>Health</th>
                  <th>Drift (PSI)</th>
                  <th>Performance</th>
                  <th>Issues</th>
                  <th>Action Taken</th>
                  <th>Errors</th>
                </tr>
              </thead>
              <tbody>
                {ticks.map((h) => (
                  <tr key={h.id}>
                    <td className="mono">#{h.id}</td>
                    <td className="mono">{new Date(h.executed_at).toLocaleString()}</td>
                    <td className="mono">{Number(h.execution_duration_ms || 0).toFixed(1)} ms</td>
                    <td>{h.model_name || (h.model_version_id ? `Version #${h.model_version_id}` : "System")}</td>
                    <td>
                      <StatusBadge label={h.health_status || "Healthy"} />
                    </td>
                    <td className="mono">
                      {Number(h.max_psi || 0).toFixed(3)} ({h.drift_detected ? "Drift" : "OK"})
                    </td>
                    <td className="mono">
                      {h.performance_results?.status === "AVAILABLE"
                        ? `${h.performance_results.live_metric?.toFixed(3)} / ${h.performance_results.baseline_metric?.toFixed(3)}`
                        : h.performance_results?.status === "UNAVAILABLE_NO_LABELS"
                          ? "Pending Labels"
                          : "-"}
                    </td>
                    <td style={{ maxWidth: 200 }}>
                      {h.detected_issues?.length ? h.detected_issues.join("; ") : "None"}
                    </td>
                    <td>{h.action_taken}</td>
                    <td style={{ color: h.error_message ? "var(--danger)" : "var(--text-muted)" }}>
                      {h.error_message || "-"}
                    </td>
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
