import React, { useState } from "react";
import { Check, RefreshCw, RotateCcw, X } from "lucide-react";
import { apiClient, extractApiError } from "../api/client";
import StatusBadge from "../components/StatusBadge";
import { EmptyState, PageStateGate } from "../components/StateBoundary";
import { useApp } from "../context/AppContext";
import { useLiveQuery } from "../hooks/useLiveQuery";

export default function RetrainingHistoryPage() {
  const { showToast } = useApp();
  const [selectedId, setSelectedId] = useState(null);
  const [triggerReason, setTriggerReason] = useState("Manual self-correction retraining");
  const [useDemoDataset, setUseDemoDataset] = useState(false);
  const [triggering, setTriggering] = useState(false);

  const { data, loading, error, reload } = useLiveQuery(async () => {
    const [runsResp, wdResp, depResp] = await Promise.all([
      apiClient.get("/retraining?limit=50"),
      apiClient.get("/watchdog/status"),
      apiClient.get("/deployments?active_only=false"),
    ]);
    return {
      runs: runsResp.data || [],
      watchdog: wdResp.data,
      deployments: depResp.data || [],
    };
  });

  const wd = data?.watchdog;

  const runs = (data?.runs || []).map((r) => ({
    id: `#${r.id}`,
    rawId: r.id,
    modelId: r.model_id,
    triggerReason: r.trigger_reason,
    championVersionId: r.champion_version_id,
    champion: `Version #${r.champion_version_id}`,
    challenger: r.challenger_version_id ? `Version #${r.challenger_version_id}` : "-",
    status: r.status,
    gateDecision:
      r.status === "AWAITING_APPROVAL"
        ? "Awaiting Approval"
        : r.status === "PENDING_LABELED_DATA"
          ? "Pending Labeled Data"
          : r.promoted
            ? "Promoted to Production"
            : "Rejected (Champion Preserved)",
    promoted: r.promoted,
    comparison: r.comparison_summary || {},
    timestamp: new Date(r.started_at).toLocaleString(),
  }));

  const selectedRun = runs.find((r) => r.id === selectedId) || runs[0] || null;

  const handleUpdatePolicy = async (patch) => {
    if (!wd) return;
    try {
      await apiClient.put("/watchdog/config", {
        enabled: wd.enabled,
        interval_seconds: wd.interval_seconds,
        min_incoming_records: wd.min_incoming_records,
        allow_auto_retrain: wd.allow_auto_retrain,
        retraining_approval_mode: wd.retraining_approval_mode,
        min_drifted_features_for_retrain: wd.min_drifted_features_for_retrain,
        auto_rollback_on_failure: wd.auto_rollback_on_failure,
        psi_warning_threshold: wd.psi_warning_threshold,
        psi_critical_threshold: wd.psi_critical_threshold,
        drift_share_threshold: wd.drift_share_threshold,
        performance_drop_threshold: wd.performance_drop_threshold,
        missing_rate_warning_threshold: wd.missing_rate_warning_threshold,
        cooldown_minutes: wd.cooldown_minutes,
        min_improvement_delta: wd.min_improvement_delta,
        min_labeled_samples_for_retraining: wd.min_labeled_samples_for_retraining ?? 5,
        repeated_drift_windows_required: wd.repeated_drift_windows_required ?? 1,
        low_confidence_threshold: wd.low_confidence_threshold ?? 0.6,
        ood_rate_warning_threshold: wd.ood_rate_warning_threshold ?? 0.15,
        ...patch,
      });
      showToast("Retraining policy updated.", "success");
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Failed to update retraining policy."), "warning");
    }
  };

  const handleTrigger = async (e) => {
    e.preventDefault();
    setTriggering(true);
    try {
      const resp = await apiClient.post("/retraining/trigger", {
        trigger_reason: triggerReason,
        use_demo_dataset: useDemoDataset,
      });
      showToast(`Retraining #${resp.data.id}: status ${resp.data.status}`, "info");
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Retraining trigger failed."), "warning");
    } finally {
      setTriggering(false);
    }
  };

  const handleApprove = async (rawId) => {
    try {
      await apiClient.post(`/retraining/${rawId}/approve`);
      showToast(`Retraining #${rawId} approved and promoted.`, "success");
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Approval failed."), "warning");
    }
  };

  const handleReject = async (rawId) => {
    try {
      await apiClient.post(`/retraining/${rawId}/reject`);
      showToast(`Retraining #${rawId} rejected. Champion preserved.`, "info");
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Rejection failed."), "warning");
    }
  };

  const handleRollbackToChampion = async (championVersionId) => {
    const dep = (data?.deployments || []).find(
      (d) => d.model_version_id === championVersionId
    );
    if (!dep) {
      showToast("No deployment record found for previous Champion.", "warning");
      return;
    }
    try {
      await apiClient.post(`/deployments/rollback/${dep.id}`);
      showToast(`Rolled back production model to Version #${championVersionId}.`, "success");
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Rollback failed."), "warning");
    }
  };

  return (
    <PageStateGate
      sectionName="Retraining History"
      liveLoading={loading}
      liveError={error}
      onRetryLive={reload}
      emptyTitle="No retraining runs recorded"
      emptyDescription="Automatic or manual retraining runs and Champion–Challenger gate outcomes will appear here."
    >
      {wd && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Self-Correction &amp; Retraining Controls</h2>
              <p className="card-subtitle">
                Configure automatic retraining permission, Champion–Challenger approval mode, or trigger manually
              </p>
            </div>
          </div>

          <div className="grid-3" style={{ marginBottom: 14 }}>
            <div>
              <span className="field-label">Automatic Retraining</span>
              <div style={{ display: "flex", gap: 8 }}>
                <button
                  type="button"
                  className={`btn btn-sm ${wd.allow_auto_retrain ? "btn-primary" : ""}`}
                  onClick={() => handleUpdatePolicy({ allow_auto_retrain: true })}
                >
                  ON (Auto)
                </button>
                <button
                  type="button"
                  className={`btn btn-sm ${!wd.allow_auto_retrain ? "btn-primary" : ""}`}
                  onClick={() => handleUpdatePolicy({ allow_auto_retrain: false })}
                >
                  OFF (Manual)
                </button>
              </div>
            </div>

            <div>
              <label className="field-label" htmlFor="ret-approval-mode">
                Retraining Approval Mode
              </label>
              <select
                id="ret-approval-mode"
                className="select"
                value={wd.retraining_approval_mode}
                onChange={(e) =>
                  handleUpdatePolicy({ retraining_approval_mode: e.target.value })
                }
              >
                <option value="auto">Auto-Promote When Gate Passes</option>
                <option value="manual_approval">Require Manual Approval Before Swap</option>
              </select>
            </div>

            <div>
              <label className="field-label" htmlFor="ret-reason">
                Manual Trigger Reason
              </label>
              <input
                id="ret-reason"
                className="input"
                value={triggerReason}
                onChange={(e) => setTriggerReason(e.target.value)}
              />
            </div>
          </div>

          <form
            onSubmit={handleTrigger}
            style={{ display: "flex", gap: 12, alignItems: "center", flexWrap: "wrap" }}
          >
            <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 13 }}>
              <input
                type="checkbox"
                checked={useDemoDataset}
                onChange={(e) => setUseDemoDataset(e.target.checked)}
              />
              <span>
                Use Demonstration Labeled Dataset (explicit demo fallback when production labels are unavailable)
              </span>
            </label>
            <button type="submit" className="btn btn-primary" disabled={triggering}>
              <RefreshCw size={14} /> {triggering ? "Retraining..." : "Trigger Manual Retraining"}
            </button>
          </form>
        </div>
      )}

      <div className="grid-asymmetric">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Champion–Challenger Retraining Logs</h2>
              <p className="card-subtitle">Traceable retraining attempts, gate outcomes, and approvals</p>
            </div>
          </div>

          {runs.length === 0 ? (
            <EmptyState
              title="No retraining runs yet"
              description="Deploy a model and trigger retraining above or let Cloud Watchdog detect multi-feature drift."
            />
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Run</th>
                    <th>Trigger Reason</th>
                    <th>Champion</th>
                    <th>Challenger</th>
                    <th>Status</th>
                    <th>Inspect</th>
                  </tr>
                </thead>
                <tbody>
                  {runs.map((run) => (
                    <tr key={run.id}>
                      <td className="mono">{run.id}</td>
                      <td>{run.triggerReason}</td>
                      <td className="mono">{run.champion}</td>
                      <td className="mono">{run.challenger}</td>
                      <td>
                        <StatusBadge label={run.status} />
                      </td>
                      <td>
                        <button
                          type="button"
                          className={`btn btn-sm ${selectedRun?.id === run.id ? "btn-primary" : ""}`}
                          onClick={() => setSelectedId(run.id)}
                        >
                          Details
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {selectedRun && (
          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Gate Comparison: {selectedRun.id}</h2>
                <p className="card-subtitle">{selectedRun.timestamp}</p>
              </div>
              <StatusBadge
                label={selectedRun.gateDecision}
                tone={
                  selectedRun.promoted
                    ? "badge-success"
                    : selectedRun.status === "AWAITING_APPROVAL"
                      ? "badge-warning"
                      : "badge-info"
                }
              />
            </div>

            <div style={{ display: "grid", gap: 12 }}>
              <div>
                <div style={{ fontSize: 12, color: "var(--text-muted)" }}>Trigger Reason</div>
                <div style={{ fontWeight: 500 }}>{selectedRun.triggerReason}</div>
              </div>

              <div className="grid-2">
                <div style={{ padding: 12, borderRadius: 8, background: "var(--bg-app)", border: "1px solid var(--border-color)" }}>
                  <div style={{ fontSize: 12, color: "var(--text-muted)" }}>Champion</div>
                  <div className="mono" style={{ fontWeight: 600, marginTop: 4 }}>
                    {selectedRun.champion}
                  </div>
                </div>
                <div style={{ padding: 12, borderRadius: 8, background: "var(--bg-app)", border: "1px solid var(--border-color)" }}>
                  <div style={{ fontSize: 12, color: "var(--text-muted)" }}>Challenger</div>
                  <div className="mono" style={{ fontWeight: 600, marginTop: 4 }}>
                    {selectedRun.challenger}
                  </div>
                </div>
              </div>

              {selectedRun.comparison.feature_compatible !== undefined && (
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                  <StatusBadge
                    label={`Feature Compatibility: ${selectedRun.comparison.feature_compatible ? "PASS" : "FAIL"}`}
                    tone={selectedRun.comparison.feature_compatible ? "badge-success" : "badge-danger"}
                  />
                  <StatusBadge
                    label={`Prediction Compatibility: ${selectedRun.comparison.prediction_compatible ? "PASS" : "FAIL"}`}
                    tone={selectedRun.comparison.prediction_compatible ? "badge-success" : "badge-danger"}
                  />
                </div>
              )}

              {selectedRun.comparison.rejection_reason && (
                <div className="banner banner-warning">
                  <strong>Rejection Reason:</strong> {selectedRun.comparison.rejection_reason}
                </div>
              )}

              {selectedRun.status === "AWAITING_APPROVAL" && (
                <div style={{ display: "flex", gap: 8 }}>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={() => handleApprove(selectedRun.rawId)}
                  >
                    <Check size={14} /> Approve &amp; Promote
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => handleReject(selectedRun.rawId)}
                  >
                    <X size={14} /> Reject Challenger
                  </button>
                </div>
              )}

              {selectedRun.promoted && (
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => handleRollbackToChampion(selectedRun.championVersionId)}
                >
                  <RotateCcw size={14} /> Rollback to Previous Champion ({selectedRun.champion})
                </button>
              )}

              <pre
                className="mono"
                style={{
                  margin: 0,
                  padding: 12,
                  borderRadius: 8,
                  background: "var(--bg-app)",
                  border: "1px solid var(--border-color)",
                  fontSize: 12,
                  overflowX: "auto",
                }}
              >
                {JSON.stringify(selectedRun.comparison, null, 2)}
              </pre>
            </div>
          </div>
        )}
      </div>
    </PageStateGate>
  );
}
