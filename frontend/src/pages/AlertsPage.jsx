import React, { useState } from "react";
import { Check, CheckCircle2, Clock, ShieldAlert } from "lucide-react";
import { apiClient, extractApiError } from "../api/client";
import MetricCard from "../components/MetricCard";
import StatusBadge from "../components/StatusBadge";
import { EmptyState, PageStateGate } from "../components/StateBoundary";
import { useApp } from "../context/AppContext";
import { useLiveQuery } from "../hooks/useLiveQuery";

export default function AlertsPage() {
  const { setLiveUnreadAlerts, showToast } = useApp();
  const [severityFilter, setSeverityFilter] = useState("ALL");
  const [categoryFilter, setCategoryFilter] = useState("ALL");
  const [resolutionFilter, setResolutionFilter] = useState("ALL");
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedAlertId, setSelectedAlertId] = useState(null);
  const [resolutionNote, setResolutionNote] = useState("Verified & resolved by operator");

  const { data: liveAlerts, loading, error, reload } = useLiveQuery(async () => {
    const resp = await apiClient.get("/alerts?limit=200");
    const items = resp.data || [];
    setLiveUnreadAlerts(items.filter((a) => a.resolution_status === "OPEN").length);
    return items;
  });

  const alerts = liveAlerts || [];
  const categories = Array.from(new Set(alerts.map((a) => a.category).filter(Boolean)));

  const filtered = alerts.filter((alert) => {
    const matchesSeverity = severityFilter === "ALL" || alert.severity === severityFilter;
    const matchesCategory = categoryFilter === "ALL" || alert.category === categoryFilter;
    const matchesResolution =
      resolutionFilter === "ALL" || alert.resolution_status === resolutionFilter;
    const q = searchQuery.trim().toLowerCase();
    const matchesQuery =
      !q ||
      alert.title.toLowerCase().includes(q) ||
      alert.message.toLowerCase().includes(q) ||
      (alert.alert_type || "").toLowerCase().includes(q);
    return matchesSeverity && matchesCategory && matchesResolution && matchesQuery;
  });

  const selectedIncident =
    filtered.find((a) => a.id === selectedAlertId) || filtered[0] || null;

  const openCount = alerts.filter((a) => a.resolution_status === "OPEN").length;
  const criticalCount = alerts.filter((a) => a.severity === "CRITICAL").length;
  const resolvedCount = alerts.filter((a) => a.resolution_status === "RESOLVED").length;

  const handleAcknowledge = async (alertId) => {
    try {
      await apiClient.post(`/alerts/${alertId}/acknowledge`);
      showToast(`Incident #${alertId} acknowledged.`, "info");
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Failed to acknowledge incident."), "warning");
    }
  };

  const handleResolve = async (alertId) => {
    try {
      await apiClient.post(`/alerts/${alertId}/resolve`, {
        resolution_notes: resolutionNote || "Resolved in Incident Center",
      });
      showToast(`Incident #${alertId} marked as RESOLVED.`, "success");
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Failed to resolve incident."), "warning");
    }
  };

  return (
    <PageStateGate
      sectionName="Incident Center"
      liveLoading={loading}
      liveError={error}
      onRetryLive={reload}
      emptyTitle="No incidents recorded"
      emptyDescription="Autonomous drift, degradation, deployment, Watchdog, and retraining incidents appear here."
    >
      <div className="grid-kpi">
        <MetricCard
          label="Open Incidents"
          value={openCount}
          footnote="Awaiting investigation"
          icon={ShieldAlert}
          tone={openCount > 0 ? "warning" : "success"}
        />
        <MetricCard
          label="Critical Alerts"
          value={criticalCount}
          footnote="Severe drift or failures"
          tone={criticalCount > 0 ? "danger" : "info"}
        />
        <MetricCard
          label="Resolved"
          value={resolvedCount}
          footnote="Closed with audit trail"
          icon={CheckCircle2}
          tone="success"
        />
        <MetricCard
          label="Total Recorded"
          value={alerts.length}
          footnote="Full alert ledger"
          icon={Clock}
          tone="accent"
        />
      </div>

      {/* Filter Bar */}
      <div className="card" style={{ padding: "14px 18px" }}>
        <div style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center", justifyContent: "space-between" }}>
          <input
            type="search"
            className="input"
            placeholder="Search incident title, message, or alert type..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            style={{ flex: "1 1 240px", maxWidth: 360 }}
            aria-label="Search incidents"
          />
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <select
              className="select select-inline"
              value={severityFilter}
              onChange={(e) => setSeverityFilter(e.target.value)}
              aria-label="Filter incidents by severity"
            >
              <option value="ALL">All Severities</option>
              <option value="CRITICAL">CRITICAL</option>
              <option value="WARNING">WARNING</option>
              <option value="INFO">INFO</option>
            </select>
            <select
              className="select select-inline"
              value={categoryFilter}
              onChange={(e) => setCategoryFilter(e.target.value)}
              aria-label="Filter incidents by category"
            >
              <option value="ALL">All Categories</option>
              {categories.map((cat) => (
                <option key={cat} value={cat}>
                  {cat}
                </option>
              ))}
            </select>
            <select
              className="select select-inline"
              value={resolutionFilter}
              onChange={(e) => setResolutionFilter(e.target.value)}
              aria-label="Filter incidents by resolution status"
            >
              <option value="ALL">All Statuses</option>
              <option value="OPEN">OPEN</option>
              <option value="RESOLVED">RESOLVED</option>
            </select>
          </div>
        </div>
      </div>

      {/* Timeline Stream + Selected Incident Detail Panel */}
      {filtered.length === 0 ? (
        <EmptyState
          title="No matching incidents"
          description="Clear search or severity filters to view historical operational alerts."
        />
      ) : (
        <div className="grid-split-ops">
          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Incident Timeline Stream</h2>
                <p className="card-subtitle">Select an incident to inspect evidence &amp; root cause</p>
              </div>
              <StatusBadge label={`${filtered.length} shown`} tone="badge-neutral" />
            </div>

            <div className="timeline">
              {filtered.map((alert) => {
                const isSelected = selectedIncident?.id === alert.id;
                return (
                  <div
                    key={alert.id}
                    className={`timeline-item ${isSelected ? "selected" : ""}`}
                    onClick={() => setSelectedAlertId(alert.id)}
                  >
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
                        <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
                          <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                            #{alert.id}
                          </span>
                          <StatusBadge label={alert.severity} />
                          <StatusBadge label={alert.resolution_status} />
                          <span className="badge badge-neutral">{alert.category}</span>
                        </div>
                        <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                          {new Date(alert.created_at).toLocaleString()}
                        </span>
                      </div>
                      <div style={{ fontWeight: 600, fontSize: 13 }}>{alert.title}</div>
                      <div className="mono" style={{ fontSize: 11.5, color: "var(--text-muted)", marginTop: 2 }}>
                        {alert.alert_type} · {alert.model_id ? `Model #${alert.model_id}` : "System"}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {selectedIncident && (
            <div className="card" style={{ alignSelf: "start", position: "sticky", top: 76 }}>
              <div className="card-header">
                <div>
                  <div style={{ display: "flex", gap: 6, marginBottom: 6, flexWrap: "wrap" }}>
                    <span className="mono" style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                      INCIDENT #{selectedIncident.id}
                    </span>
                    <StatusBadge label={selectedIncident.severity} />
                    <StatusBadge label={selectedIncident.resolution_status} />
                  </div>
                  <h2 className="card-title">{selectedIncident.title}</h2>
                </div>
              </div>

              <div style={{ display: "grid", gap: 12 }}>
                <div className="panel-elevated">
                  <div className="kpi-label">What Happened</div>
                  <div style={{ fontSize: 13, marginTop: 4 }}>{selectedIncident.message}</div>
                </div>

                <div className="grid-2" style={{ gap: 10 }}>
                  <div className="panel-elevated">
                    <div className="kpi-label">Affected Model</div>
                    <div className="mono" style={{ fontWeight: 600, marginTop: 4 }}>
                      {selectedIncident.model_id ? `Model #${selectedIncident.model_id}` : "Platform-Wide"}
                      {selectedIncident.model_version_id ? ` (v#${selectedIncident.model_version_id})` : ""}
                    </div>
                  </div>
                  <div className="panel-elevated">
                    <div className="kpi-label">Timestamp &amp; Type</div>
                    <div className="mono" style={{ fontSize: 11.5, marginTop: 4 }}>
                      {selectedIncident.alert_type}
                    </div>
                    <div className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                      {new Date(selectedIncident.created_at).toLocaleString()}
                    </div>
                  </div>
                </div>

                <div className="panel-elevated">
                  <div className="kpi-label">Monitoring Evidence &amp; Root Cause Context</div>
                  {selectedIncident.details ? (
                    <pre
                      className="mono"
                      style={{
                        margin: "6px 0 0",
                        fontSize: 11.5,
                        overflowX: "auto",
                        color: "var(--text-secondary)",
                      }}
                    >
                      {JSON.stringify(selectedIncident.details, null, 2)}
                    </pre>
                  ) : (
                    <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 4 }}>
                      Alert recorded under {selectedIncident.category} category without extra JSON payload.
                    </div>
                  )}
                </div>

                <div className="panel-elevated">
                  <div className="kpi-label">Corrective Action &amp; Resolution History</div>
                  {selectedIncident.resolution_status === "RESOLVED" ? (
                    <div style={{ fontSize: 12.5, marginTop: 4 }}>
                      <div>
                        <strong>Status:</strong> Resolved{" "}
                        {selectedIncident.resolved_at
                          ? `at ${new Date(selectedIncident.resolved_at).toLocaleString()}`
                          : ""}
                      </div>
                      <div style={{ color: "var(--text-muted)", marginTop: 2 }}>
                        Notes: {selectedIncident.resolution_notes || "Marked resolved"}
                      </div>
                    </div>
                  ) : (
                    <div style={{ display: "grid", gap: 8, marginTop: 6 }}>
                      <input
                        className="input"
                        value={resolutionNote}
                        onChange={(e) => setResolutionNote(e.target.value)}
                        placeholder="Resolution notes..."
                        aria-label="Resolution notes"
                      />
                      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                        {!selectedIncident.acknowledged && (
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => handleAcknowledge(selectedIncident.id)}
                          >
                            <Check size={13} /> Acknowledge
                          </button>
                        )}
                        <button
                          type="button"
                          className="btn btn-sm btn-primary"
                          onClick={() => handleResolve(selectedIncident.id)}
                        >
                          <CheckCircle2 size={13} /> Mark Resolved
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </PageStateGate>
  );
}
