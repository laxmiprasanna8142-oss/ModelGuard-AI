import React, { useEffect, useState } from "react";
import {
  Activity,
  Bot,
  Moon,
  RefreshCw,
  Save,
  ShieldCheck,
  Sliders,
  Sun,
  User,
} from "lucide-react";
import { apiClient, extractApiError } from "../api/client";
import StatusBadge from "../components/StatusBadge";
import { DEFAULT_WATCHDOG_SETTINGS, useApp } from "../context/AppContext";

export default function SettingsPage() {
  const {
    theme,
    setTheme,
    viewMode,
    setViewMode,
    backendHealth,
    checkBackendHealth,
    currentUser,
    setAuthModalOpen,
    logoutUser,
    showToast,
  } = useApp();

  const [formState, setFormState] = useState({
    ...DEFAULT_WATCHDOG_SETTINGS,
    retrainingApprovalMode: "auto",
    minDriftedFeaturesForRetrain: 2,
    autoRollbackOnFailure: true,
    missingRateWarningThreshold: 0.05,
    minLabeledSamplesForRetraining: 5,
    repeatedDriftWindowsRequired: 1,
    lowConfidenceThreshold: 0.6,
    oodRateWarningThreshold: 0.15,
  });
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    apiClient
      .get("/watchdog/status")
      .then((resp) => {
        const d = resp.data;
        setFormState({
          enabled: d.enabled,
          intervalSeconds: d.interval_seconds,
          minIncomingRecords: d.min_incoming_records,
          allowAutoRetrain: d.allow_auto_retrain,
          retrainingApprovalMode: d.retraining_approval_mode || "auto",
          minDriftedFeaturesForRetrain: d.min_drifted_features_for_retrain ?? 2,
          autoRollbackOnFailure: d.auto_rollback_on_failure !== false,
          psiWarningThreshold: d.psi_warning_threshold,
          psiCriticalThreshold: d.psi_critical_threshold,
          driftShareThreshold: d.drift_share_threshold,
          performanceDropThreshold: d.performance_drop_threshold,
          missingRateWarningThreshold: d.missing_rate_warning_threshold ?? 0.05,
          cooldownMinutes: d.cooldown_minutes,
          minImprovementDelta: d.min_improvement_delta,
          minLabeledSamplesForRetraining: d.min_labeled_samples_for_retraining ?? 5,
          repeatedDriftWindowsRequired: d.repeated_drift_windows_required ?? 1,
          lowConfidenceThreshold: d.low_confidence_threshold ?? 0.6,
          oodRateWarningThreshold: d.ood_rate_warning_threshold ?? 0.15,
        });
      })
      .catch(() => {});
  }, [currentUser]);

  const handleField = (key, value) => {
    setFormState((prev) => ({ ...prev, [key]: value }));
  };

  const handleSave = async (e) => {
    e.preventDefault();
    setSaving(true);
    try {
      await apiClient.put("/watchdog/config", {
        enabled: formState.enabled,
        interval_seconds: Number(formState.intervalSeconds),
        min_incoming_records: Number(formState.minIncomingRecords || 10),
        allow_auto_retrain: formState.allowAutoRetrain !== false,
        retraining_approval_mode: formState.retrainingApprovalMode || "auto",
        min_drifted_features_for_retrain: Number(formState.minDriftedFeaturesForRetrain || 2),
        auto_rollback_on_failure: formState.autoRollbackOnFailure !== false,
        psi_warning_threshold: Number(formState.psiWarningThreshold),
        psi_critical_threshold: Number(formState.psiCriticalThreshold),
        drift_share_threshold: Number(formState.driftShareThreshold),
        performance_drop_threshold: Number(formState.performanceDropThreshold),
        missing_rate_warning_threshold: Number(formState.missingRateWarningThreshold),
        cooldown_minutes: Number(formState.cooldownMinutes),
        min_improvement_delta: Number(formState.minImprovementDelta),
        min_labeled_samples_for_retraining: Number(formState.minLabeledSamplesForRetraining || 5),
        repeated_drift_windows_required: Number(formState.repeatedDriftWindowsRequired || 1),
        low_confidence_threshold: Number(formState.lowConfidenceThreshold || 0.6),
        ood_rate_warning_threshold: Number(formState.oodRateWarningThreshold || 0.15),
      });
      showToast("All monitoring, Watchdog, and retraining policies saved.", "success");
    } catch (err) {
      showToast(extractApiError(err, "Failed to update configuration."), "warning");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      {/* Top Row: User Profile + Theme & UI Diagnostics */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">User Profile &amp; Platform Connectivity</h2>
              <p className="card-subtitle">Operator identity and live FastAPI / PostgreSQL status</p>
            </div>
            <User size={17} style={{ color: "var(--accent)" }} />
          </div>

          <div style={{ display: "grid", gap: 12 }}>
            <div className="panel-elevated" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
              <div>
                <div className="kpi-label">Authenticated Operator</div>
                <div style={{ fontWeight: 700, marginTop: 2 }}>
                  {currentUser ? currentUser.full_name : "Not signed in"}
                </div>
                <div className="mono" style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                  {currentUser ? `${currentUser.email} (${currentUser.role})` : "JWT required for protected APIs"}
                </div>
              </div>
              {currentUser ? (
                <button type="button" className="btn btn-sm" onClick={logoutUser}>
                  Sign Out
                </button>
              ) : (
                <button type="button" className="btn btn-sm btn-primary" onClick={() => setAuthModalOpen(true)}>
                  Sign In / Register
                </button>
              )}
            </div>

            <div className="panel-elevated" style={{ display: "grid", gap: 6 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span className="kpi-label">API &amp; Database Health</span>
                <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                  <StatusBadge
                    label={backendHealth.status.toUpperCase()}
                    tone={
                      backendHealth.status === "ok"
                        ? "badge-success"
                        : backendHealth.status === "degraded"
                          ? "badge-warning"
                          : "badge-danger"
                    }
                  />
                  <button type="button" className="btn btn-sm" onClick={checkBackendHealth}>
                    <RefreshCw size={12} /> Check
                  </button>
                </div>
              </div>
              <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>{backendHealth.detail}</div>
            </div>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Theme Preferences &amp; UI State Mode</h2>
              <p className="card-subtitle">Switch between default dark infrastructure theme and light theme</p>
            </div>
            {theme === "dark" ? <Moon size={17} style={{ color: "var(--accent)" }} /> : <Sun size={17} style={{ color: "var(--warning)" }} />}
          </div>

          <div style={{ display: "grid", gap: 14 }}>
            <div>
              <span className="field-label">Interface Theme</span>
              <div style={{ display: "flex", gap: 8 }}>
                <button
                  type="button"
                  className={`btn ${theme === "dark" ? "btn-primary" : ""}`}
                  onClick={() => setTheme("dark")}
                >
                  <Moon size={14} /> Dark Operations (Default)
                </button>
                <button
                  type="button"
                  className={`btn ${theme === "light" ? "btn-primary" : ""}`}
                  onClick={() => setTheme("light")}
                >
                  <Sun size={14} /> Light Theme
                </button>
              </div>
            </div>

            <div>
              <label className="field-label" htmlFor="settings-view-mode">
                UI State Preview Mode
              </label>
              <select
                id="settings-view-mode"
                className="select"
                value={viewMode}
                onChange={(e) => setViewMode(e.target.value)}
              >
                <option value="live">Live Backend (Production Mode)</option>
                <option value="loading">Loading State (Skeleton Preview)</option>
                <option value="empty">Empty State Preview</option>
                <option value="error">Error Boundary Preview</option>
              </select>
            </div>
          </div>
        </div>
      </div>

      {/* Unified Monitoring, Drift, Performance, Watchdog Schedule & Retraining Policy Form */}
      <form onSubmit={handleSave} style={{ display: "flex", flexDirection: "column", gap: 18 }}>
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Autonomous Operations &amp; Threshold Policies</h2>
              <p className="card-subtitle">
                Persisted to backend configuration via PUT /api/v1/watchdog/config
              </p>
            </div>
            <button type="submit" className="btn btn-primary" disabled={saving}>
              <Save size={14} /> {saving ? "Saving..." : "Save All Policies"}
            </button>
          </div>

          <div className="grid-2" style={{ gap: 16 }}>
            {/* Monitoring Configuration & Watchdog Schedule */}
            <div className="panel-elevated" style={{ display: "grid", gap: 12 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 700 }}>
                <Bot size={15} style={{ color: "var(--accent)" }} /> Watchdog Schedule &amp; Monitoring Config
              </div>
              <div className="grid-2" style={{ gap: 10 }}>
                <div>
                  <label className="field-label" htmlFor="wd-enabled">Scheduler State</label>
                  <select
                    id="wd-enabled"
                    className="select"
                    value={String(formState.enabled)}
                    onChange={(e) => handleField("enabled", e.target.value === "true")}
                  >
                    <option value="true">Enabled</option>
                    <option value="false">Paused</option>
                  </select>
                </div>
                <div>
                  <label className="field-label" htmlFor="wd-interval">Watchdog Interval (sec)</label>
                  <input
                    id="wd-interval"
                    className="input"
                    type="number"
                    min="1"
                    max="3600"
                    value={formState.intervalSeconds}
                    onChange={(e) => handleField("intervalSeconds", Number(e.target.value))}
                  />
                </div>
                <div>
                  <label className="field-label" htmlFor="wd-min-rec">Min Incoming Samples</label>
                  <input
                    id="wd-min-rec"
                    className="input"
                    type="number"
                    min="5"
                    max="1000"
                    value={formState.minIncomingRecords}
                    onChange={(e) => handleField("minIncomingRecords", Number(e.target.value))}
                  />
                </div>
                <div>
                  <label className="field-label" htmlFor="wd-miss">Missing Rate Warning</label>
                  <input
                    id="wd-miss"
                    className="input"
                    type="number"
                    step="0.01"
                    min="0.01"
                    max="0.9"
                    value={formState.missingRateWarningThreshold}
                    onChange={(e) => handleField("missingRateWarningThreshold", Number(e.target.value))}
                  />
                </div>
              </div>
            </div>

            {/* Drift Thresholds */}
            <div className="panel-elevated" style={{ display: "grid", gap: 12 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 700 }}>
                <Activity size={15} style={{ color: "var(--warning)" }} /> Drift Thresholds
              </div>
              <div className="grid-2" style={{ gap: 10 }}>
                <div>
                  <label className="field-label" htmlFor="wd-psi-warn">PSI Warning Threshold</label>
                  <input
                    id="wd-psi-warn"
                    className="input"
                    type="number"
                    step="0.01"
                    min="0.01"
                    max="2"
                    value={formState.psiWarningThreshold}
                    onChange={(e) => handleField("psiWarningThreshold", Number(e.target.value))}
                  />
                </div>
                <div>
                  <label className="field-label" htmlFor="wd-psi-crit">PSI Critical Threshold</label>
                  <input
                    id="wd-psi-crit"
                    className="input"
                    type="number"
                    step="0.01"
                    min="0.05"
                    max="5"
                    value={formState.psiCriticalThreshold}
                    onChange={(e) => handleField("psiCriticalThreshold", Number(e.target.value))}
                  />
                </div>
                <div>
                  <label className="field-label" htmlFor="wd-drift-share">Drift Share Trigger</label>
                  <input
                    id="wd-drift-share"
                    className="input"
                    type="number"
                    step="0.05"
                    min="0.05"
                    max="1"
                    value={formState.driftShareThreshold}
                    onChange={(e) => handleField("driftShareThreshold", Number(e.target.value))}
                  />
                </div>
                <div>
                  <label className="field-label" htmlFor="wd-min-feat">Min Drifted Features</label>
                  <input
                    id="wd-min-feat"
                    className="input"
                    type="number"
                    min="1"
                    max="50"
                    value={formState.minDriftedFeaturesForRetrain}
                    onChange={(e) => handleField("minDriftedFeaturesForRetrain", Number(e.target.value))}
                  />
                </div>
              </div>
            </div>

            {/* Performance Thresholds */}
            <div className="panel-elevated" style={{ display: "grid", gap: 12 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 700 }}>
                <Sliders size={15} style={{ color: "var(--info)" }} /> Performance Thresholds
              </div>
              <div className="grid-2" style={{ gap: 10 }}>
                <div>
                  <label className="field-label" htmlFor="wd-perf-drop">Max Allowed Metric Drop</label>
                  <input
                    id="wd-perf-drop"
                    className="input"
                    type="number"
                    step="0.01"
                    min="0.01"
                    max="0.9"
                    value={formState.performanceDropThreshold}
                    onChange={(e) => handleField("performanceDropThreshold", Number(e.target.value))}
                  />
                </div>
                <div>
                  <label className="field-label" htmlFor="wd-min-imp">Min Challenger Improvement</label>
                  <input
                    id="wd-min-imp"
                    className="input"
                    type="number"
                    step="0.01"
                    min="0"
                    max="0.5"
                    value={formState.minImprovementDelta}
                    onChange={(e) => handleField("minImprovementDelta", Number(e.target.value))}
                  />
                </div>
              </div>
            </div>

            {/* Retraining Policies */}
            <div className="panel-elevated" style={{ display: "grid", gap: 12 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 700 }}>
                <ShieldCheck size={15} style={{ color: "var(--success)" }} /> Retraining &amp; Rollback Policies
              </div>
              <div className="grid-2" style={{ gap: 10 }}>
                <div>
                  <label className="field-label" htmlFor="wd-auto-ret">Automatic Retraining</label>
                  <select
                    id="wd-auto-ret"
                    className="select"
                    value={String(formState.allowAutoRetrain)}
                    onChange={(e) => handleField("allowAutoRetrain", e.target.value === "true")}
                  >
                    <option value="true">Enabled (Self-Correcting)</option>
                    <option value="false">Disabled (Manual Trigger Only)</option>
                  </select>
                </div>
                <div>
                  <label className="field-label" htmlFor="wd-app-mode">Approval Mode</label>
                  <select
                    id="wd-app-mode"
                    className="select"
                    value={formState.retrainingApprovalMode}
                    onChange={(e) => handleField("retrainingApprovalMode", e.target.value)}
                  >
                    <option value="auto">Auto-Promote When Gate Passes</option>
                    <option value="manual_approval">Manual Approval Required</option>
                  </select>
                </div>
                <div>
                  <label className="field-label" htmlFor="wd-cooldown">Cooldown (minutes)</label>
                  <input
                    id="wd-cooldown"
                    className="input"
                    type="number"
                    min="0"
                    max="1440"
                    value={formState.cooldownMinutes}
                    onChange={(e) => handleField("cooldownMinutes", Number(e.target.value))}
                  />
                </div>
                <div>
                  <label className="field-label" htmlFor="wd-rollback">Auto-Rollback on Failure</label>
                  <select
                    id="wd-rollback"
                    className="select"
                    value={String(formState.autoRollbackOnFailure)}
                    onChange={(e) => handleField("autoRollbackOnFailure", e.target.value === "true")}
                  >
                    <option value="true">Enabled</option>
                    <option value="false">Disabled</option>
                  </select>
                </div>
                <div>
                  <label className="field-label" htmlFor="wd-min-lbl">Min Labeled Samples (Retrain)</label>
                  <input
                    id="wd-min-lbl"
                    className="input"
                    type="number"
                    min="5"
                    max="5000"
                    value={formState.minLabeledSamplesForRetraining}
                    onChange={(e) => handleField("minLabeledSamplesForRetraining", Number(e.target.value))}
                  />
                </div>
                <div>
                  <label className="field-label" htmlFor="wd-rep-win">Repeated Drift Windows</label>
                  <input
                    id="wd-rep-win"
                    className="input"
                    type="number"
                    min="1"
                    max="20"
                    value={formState.repeatedDriftWindowsRequired}
                    onChange={(e) => handleField("repeatedDriftWindowsRequired", Number(e.target.value))}
                  />
                </div>
                <div>
                  <label className="field-label" htmlFor="wd-low-conf">Low Confidence Threshold</label>
                  <input
                    id="wd-low-conf"
                    className="input"
                    type="number"
                    step="0.05"
                    min="0.1"
                    max="0.99"
                    value={formState.lowConfidenceThreshold}
                    onChange={(e) => handleField("lowConfidenceThreshold", Number(e.target.value))}
                  />
                </div>
                <div>
                  <label className="field-label" htmlFor="wd-ood-warn">OOD Anomaly Rate Warning</label>
                  <input
                    id="wd-ood-warn"
                    className="input"
                    type="number"
                    step="0.05"
                    min="0.01"
                    max="1.0"
                    value={formState.oodRateWarningThreshold}
                    onChange={(e) => handleField("oodRateWarningThreshold", Number(e.target.value))}
                  />
                </div>
              </div>
            </div>
          </div>
        </div>
      </form>
    </div>
  );
}
