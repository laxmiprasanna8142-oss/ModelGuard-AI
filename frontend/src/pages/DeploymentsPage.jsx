import React, { useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, Copy, Rocket, RotateCcw, Sparkles } from "lucide-react";
import { apiClient, extractApiError } from "../api/client";
import MetricCard from "../components/MetricCard";
import StatusBadge from "../components/StatusBadge";
import { EmptyState, PageStateGate } from "../components/StateBoundary";
import { useApp } from "../context/AppContext";
import { useLiveQuery } from "../hooks/useLiveQuery";

export default function DeploymentsPage() {
  const { showToast } = useApp();
  const endpointUrl = `${window.location.origin}/api/v1/predictions/predict`;

  const [selectedVersionId, setSelectedVersionId] = useState("");
  const [deployNotes, setDeployNotes] = useState("");
  const [deploying, setDeploying] = useState(false);

  const { data, loading, error, reload } = useLiveQuery(async () => {
    const [detailedResp, versionsResp, predsResp] = await Promise.all([
      apiClient.get("/deployments/detailed"),
      apiClient.get("/models/versions"),
      apiClient.get("/predictions?limit=8").catch(() => ({ data: [] })),
    ]);
    return {
      deployments: detailedResp.data || [],
      versions: versionsResp.data || [],
      recentPredictions: predsResp.data || [],
    };
  });

  const deployableVersions = (data?.versions || []).filter(
    (v) => v.status !== "Rejected"
  );
  const chosenVersionId = selectedVersionId || deployableVersions[0]?.id || "";
  const chosenVersion = deployableVersions.find(
    (v) => String(v.id) === String(chosenVersionId)
  );

  const handleDeploy = async (e) => {
    e.preventDefault();
    if (!chosenVersionId) {
      showToast("Train a model first before deploying.", "warning");
      return;
    }
    setDeploying(true);
    try {
      await apiClient.post("/deployments/deploy", {
        model_version_id: Number(chosenVersionId),
        notes: deployNotes || "Production release",
      });
      showToast(`Model version #${chosenVersionId} loaded from Joblib and deployed.`, "success");
      setDeployNotes("");
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Deployment failed."), "warning");
    } finally {
      setDeploying(false);
    }
  };

  const handleCopyEndpoint = async () => {
    try {
      await navigator.clipboard.writeText(endpointUrl);
      showToast("Prediction endpoint URL copied.", "success");
    } catch {
      showToast("Clipboard unavailable.", "warning");
    }
  };

  const handleRollback = async (deploymentId) => {
    try {
      await apiClient.post(`/deployments/rollback/${deploymentId}`);
      showToast(`Rolled back to deployment #${deploymentId}.`, "success");
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Rollback failed."), "warning");
    }
  };

  const deployments = data?.deployments || [];
  const activeList = deployments.filter((d) => d.is_active);
  const recentPreds = data?.recentPredictions || [];

  return (
    <PageStateGate
      sectionName="Deployments"
      liveLoading={loading}
      liveError={error}
      onRetryLive={reload}
      emptyTitle="No active model deployments"
      emptyDescription="Select a trained model version below to promote it to production serving."
    >
      <div className="grid-kpi">
        <MetricCard
          label="Active Endpoints"
          value={activeList.length}
          footnote="Serving /api/v1/predictions/predict"
          icon={Rocket}
          tone="success"
        />
        <MetricCard
          label="Deployment Releases"
          value={deployments.length}
          footnote="Audit history & rollback targets"
          tone="accent"
        />
        <MetricCard
          label="Recent Requests"
          value={recentPreds.length}
          footnote="Latest logged predictions"
          icon={Sparkles}
          tone="info"
        />
      </div>

      <div className="grid-split-ops">
        <form className="card" onSubmit={handleDeploy}>
          <div className="card-header">
            <div>
              <h2 className="card-title">Promote Version to Production</h2>
              <p className="card-subtitle">
                Loads verified Joblib bundle and switches inference routing
              </p>
            </div>
            <Rocket size={17} style={{ color: "var(--accent)" }} />
          </div>

          <div style={{ display: "grid", gap: 12 }}>
            <div>
              <label className="field-label" htmlFor="dep-version">
                Model Version
              </label>
              <select
                id="dep-version"
                className="select"
                value={chosenVersionId}
                onChange={(e) => setSelectedVersionId(e.target.value)}
              >
                {deployableVersions.length === 0 ? (
                  <option value="">No trained versions available</option>
                ) : (
                  deployableVersions.map((v) => (
                    <option key={v.id} value={v.id}>
                      #{v.id} {v.version_tag} — {v.algorithm} ({v.primary_metric_name}:{" "}
                      {v.primary_metric_value !== null && v.primary_metric_value !== undefined
                        ? Number(v.primary_metric_value).toFixed(3)
                        : "N/A"}
                      ) [{v.status}]
                    </option>
                  ))
                )}
              </select>
            </div>

            <div>
              <label className="field-label" htmlFor="dep-notes">
                Release Notes
              </label>
              <input
                id="dep-notes"
                className="input"
                value={deployNotes}
                onChange={(e) => setDeployNotes(e.target.value)}
                placeholder="Production release v1"
              />
            </div>

            {chosenVersion && (
              <div className="sub-surface" style={{ fontSize: 12 }}>
                <strong>Schema ({chosenVersion.feature_columns?.length || 0} features):</strong>{" "}
                <span className="mono" style={{ color: "var(--text-secondary)" }}>
                  {(chosenVersion.feature_columns || []).join(", ")}
                </span>
              </div>
            )}

            <button
              type="submit"
              className="btn btn-primary"
              disabled={deploying || !chosenVersionId}
            >
              <Rocket size={14} />
              <span>{deploying ? "Deploying..." : "Deploy Selected Model"}</span>
            </button>
          </div>
        </form>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Active Production Endpoints</h2>
              <p className="card-subtitle">Live serving status and input schema</p>
            </div>
          </div>

          {activeList.length === 0 ? (
            <EmptyState
              title="No active production deployments"
              description="Deploy a model version on the left to activate inference."
            />
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              {activeList.map((item) => (
                <div key={item.id} className="panel-elevated" style={{ display: "grid", gap: 10 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                    <div>
                      <div style={{ fontWeight: 700, fontSize: 14.5 }}>
                        {item.model_name}{" "}
                        <span className="mono" style={{ color: "var(--accent)" }}>
                          {item.version_tag}
                        </span>
                      </div>
                      <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
                        {item.algorithm} · {item.task_type} · {item.primary_metric_name}:{" "}
                        {item.primary_metric_value?.toFixed(4)}
                      </div>
                    </div>
                    <StatusBadge label={item.lifecycle_status || "Deployed"} />
                  </div>

                  <div
                    className="sub-surface"
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      gap: 8,
                      flexWrap: "wrap",
                    }}
                  >
                    <code style={{ fontSize: 11.5 }}>POST {endpointUrl}</code>
                    <div style={{ display: "flex", gap: 6 }}>
                      <button type="button" className="btn btn-sm" onClick={handleCopyEndpoint}>
                        <Copy size={12} /> Copy
                      </button>
                      <Link to="/predictions" className="btn btn-sm btn-primary">
                        Test Endpoint <ArrowRight size={12} />
                      </Link>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Recent Prediction Requests & Audit History */}
      <div className="grid-split-ops">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Recent Prediction Requests</h2>
              <p className="card-subtitle">Live inference payloads served by active endpoint</p>
            </div>
            <Link to="/predictions" className="btn btn-sm">
              Full Console <ArrowRight size={13} />
            </Link>
          </div>
          {recentPreds.length === 0 ? (
            <EmptyState title="No inference traffic yet" description="Run predictions to verify live latency and output." />
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Version</th>
                    <th>Predicted</th>
                    <th>Latency</th>
                    <th>Timestamp</th>
                  </tr>
                </thead>
                <tbody>
                  {recentPreds.map((p) => (
                    <tr key={p.id}>
                      <td className="mono">#{p.id}</td>
                      <td className="mono">v#{p.model_version_id}</td>
                      <td className="mono" style={{ fontWeight: 600 }}>{String(p.predicted_value)}</td>
                      <td className="mono">{p.latency_ms} ms</td>
                      <td className="mono">{new Date(p.created_at).toLocaleTimeString()}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Deployment Audit &amp; Rollback</h2>
              <p className="card-subtitle">Restore prior verified releases cleanly</p>
            </div>
          </div>
          {deployments.length === 0 ? (
            <div style={{ color: "var(--text-muted)", fontSize: 12.5 }}>No deployments recorded.</div>
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Release</th>
                    <th>Model</th>
                    <th>Status</th>
                    <th>Timestamp</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {deployments.map((dep) => (
                    <tr key={dep.id}>
                      <td className="mono">#{dep.id}</td>
                      <td>
                        <div style={{ fontWeight: 600 }}>{dep.model_name}</div>
                        <div className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                          {dep.version_tag}
                        </div>
                      </td>
                      <td>
                        <StatusBadge label={dep.is_active ? dep.lifecycle_status : "Archived"} />
                      </td>
                      <td className="mono">{new Date(dep.deployed_at).toLocaleString()}</td>
                      <td>
                        {!dep.is_active ? (
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => handleRollback(dep.id)}
                          >
                            <RotateCcw size={12} /> Rollback
                          </button>
                        ) : (
                          <span className="mono" style={{ fontSize: 11, color: "var(--success)" }}>
                            Serving
                          </span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </PageStateGate>
  );
}
