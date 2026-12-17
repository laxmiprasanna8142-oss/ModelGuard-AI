import React, { useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, Boxes, FlaskConical, Rocket } from "lucide-react";
import { apiClient, extractApiError } from "../api/client";
import MetricCard from "../components/MetricCard";
import PlotlyChart from "../components/PlotlyChart";
import StatusBadge from "../components/StatusBadge";
import { EmptyState, PageStateGate } from "../components/StateBoundary";
import { useApp } from "../context/AppContext";
import { useLiveQuery } from "../hooks/useLiveQuery";

export default function RegistryPage() {
  const { showToast } = useApp();
  const [statusFilter, setStatusFilter] = useState("ALL");
  const [originFilter, setOriginFilter] = useState("ALL");
  const [selectedVersionId, setSelectedVersionId] = useState(null);
  const [shapReport, setShapReport] = useState(null);
  const [loadingShap, setLoadingShap] = useState(false);

  const { data, loading, error, reload } = useLiveQuery(async () => {
    const [versionsResp, modelsResp, datasetsResp] = await Promise.all([
      apiClient.get("/models/versions"),
      apiClient.get("/models"),
      apiClient.get("/datasets").catch(() => ({ data: [] })),
    ]);
    return {
      versions: versionsResp.data || [],
      models: modelsResp.data || [],
      datasets: datasetsResp.data || [],
    };
  });

  const modelMap = Object.fromEntries((data?.models || []).map((m) => [m.id, m]));
  const datasetMap = Object.fromEntries((data?.datasets || []).map((d) => [d.id, d]));

  const versions = (data?.versions || []).map((v) => ({
    ...v,
    modelName: modelMap[v.model_id]?.name || `Model #${v.model_id}`,
    datasetName: v.dataset_id
      ? datasetMap[v.dataset_id]?.name || `Dataset #${v.dataset_id}`
      : v.import_metadata?.external_dataset_name || "External / Imported",
  }));

  const filteredVersions = versions.filter((v) => {
    const statusOk =
      statusFilter === "ALL" || v.status.toLowerCase() === statusFilter.toLowerCase();
    const originOk =
      originFilter === "ALL" || (v.origin || "TRAINED").toUpperCase() === originFilter;
    return statusOk && originOk;
  });

  const inspected =
    filteredVersions.find((v) => v.id === selectedVersionId) || filteredVersions[0] || null;

  const handleDeploy = async (versionId) => {
    try {
      await apiClient.post("/deployments/deploy", {
        model_version_id: versionId,
        notes: "Promoted from Model Registry",
      });
      showToast(`Model version #${versionId} deployed to production.`, "success");
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Deployment failed."), "warning");
    }
  };

  const handleComputeShap = async (versionId) => {
    setLoadingShap(true);
    try {
      const resp = await apiClient.get(`/models/versions/${versionId}/explain`);
      setShapReport(resp.data);
      showToast(`Computed global SHAP via ${resp.data.explainer}.`, "success");
    } catch (err) {
      showToast(extractApiError(err, "SHAP computation failed."), "warning");
    } finally {
      setLoadingShap(false);
    }
  };

  const deployedCount = versions.filter((v) =>
    ["Deployed", "Monitoring", "Drift detected", "Retraining"].includes(v.status)
  ).length;

  const firstTwo = versions.slice(0, 2);
  const metricKeys = firstTwo[0]?.metrics
    ? Object.keys(firstTwo[0].metrics).filter((k) => typeof firstTwo[0].metrics[k] === "number")
    : [];
  const compareTraces = firstTwo.map((v, idx) => ({
    x: metricKeys,
    y: metricKeys.map((k) => v.metrics?.[k] ?? 0),
    type: "bar",
    name: `${v.modelName} ${v.version_tag}`,
    marker: { color: idx === 0 ? "#3b82f6" : "#7c3aed" },
  }));

  return (
    <PageStateGate
      sectionName="Model Registry"
      liveLoading={loading}
      liveError={error}
      onRetryLive={reload}
      emptyTitle="No model versions registered"
      emptyDescription="Train a Scikit-learn model on Model Training to register versioned Joblib bundles."
    >
      <div className="grid-kpi">
        <MetricCard
          label="Logical Models"
          value={data?.models?.length ?? 0}
          footnote="Distinct model identities"
          icon={Boxes}
          tone="accent"
        />
        <MetricCard
          label="Registered Versions"
          value={versions.length}
          footnote="Immutable Joblib artifacts"
          tone="info"
        />
        <MetricCard
          label="Production Active"
          value={deployedCount}
          footnote="Currently serving traffic"
          icon={Rocket}
          tone="success"
        />
      </div>

      <div className="grid-split-ops">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Model Version Registry</h2>
              <p className="card-subtitle">
                Identity, algorithm, dataset lineage, metrics, and deployment lifecycle
              </p>
            </div>
            <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
              <select
                className="select select-inline"
                value={originFilter}
                onChange={(e) => setOriginFilter(e.target.value)}
                aria-label="Filter models by origin"
              >
                <option value="ALL">All Origins</option>
                <option value="TRAINED">TRAINED</option>
                <option value="IMPORTED">IMPORTED</option>
              </select>
              <select
                className="select select-inline"
                value={statusFilter}
                onChange={(e) => setStatusFilter(e.target.value)}
                aria-label="Filter models by status"
              >
                <option value="ALL">All Statuses</option>
                <option value="Trained">Trained</option>
                <option value="Ready for deployment">Ready for deployment</option>
                <option value="Deployed">Deployed</option>
                <option value="Monitoring">Monitoring</option>
                <option value="Drift detected">Drift detected</option>
                <option value="Retraining">Retraining</option>
                <option value="Archived">Archived</option>
                <option value="Rejected">Rejected</option>
              </select>
              <Link to="/evolution" className="btn btn-sm">
                <FlaskConical size={13} /> Evolution Lab
              </Link>
            </div>
          </div>

          {filteredVersions.length === 0 ? (
            <EmptyState
              title="No matching versions"
              description="Adjust status filters or train a new model."
            />
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Identity &amp; Version</th>
                    <th>Algorithm</th>
                    <th>Dataset</th>
                    <th>Validation Metric</th>
                    <th>Status</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredVersions.map((v) => {
                    const isDeployed = ["Deployed", "Monitoring", "Drift detected", "Retraining"].includes(
                      v.status
                    );
                    return (
                      <tr
                        key={v.id}
                        className={inspected?.id === v.id ? "selected-row" : ""}
                        onClick={() => setSelectedVersionId(v.id)}
                        style={{ cursor: "pointer" }}
                      >
                        <td>
                          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                            <strong>{v.modelName}</strong>
                            <StatusBadge label={v.origin || "TRAINED"} />
                          </div>
                          <div className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                            {v.version_tag} (#{v.id}) · {v.trigger_source}
                          </div>
                        </td>
                        <td className="mono">{v.algorithm}</td>
                        <td>{v.datasetName}</td>
                        <td className="mono" style={{ fontWeight: 600 }}>
                          {v.primary_metric_value !== null && v.primary_metric_value !== undefined
                            ? `${v.primary_metric_name}: ${Number(v.primary_metric_value).toFixed(4)}`
                            : "Not provided"}
                        </td>
                        <td>
                          <StatusBadge label={v.status} />
                        </td>
                        <td>
                          {!isDeployed && v.status !== "Rejected" ? (
                            <button
                              type="button"
                              className="btn btn-sm btn-primary"
                              onClick={(e) => {
                                e.stopPropagation();
                                handleDeploy(v.id);
                              }}
                            >
                              Deploy
                            </button>
                          ) : (
                            <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                              {isDeployed ? "Live" : "Blocked"}
                            </span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">
                {inspected
                  ? `${inspected.modelName} (${inspected.version_tag})`
                  : "Model Version Inspector"}
              </h2>
              <p className="card-subtitle">Artifact metadata, training metrics, and lineage</p>
            </div>
            {inspected && <StatusBadge label={inspected.status} />}
          </div>

          {!inspected ? (
            <EmptyState title="Select a version" description="Click any version row to inspect its full metadata." />
          ) : (
            <div style={{ display: "grid", gap: 12 }}>
              <div className="grid-2" style={{ gap: 10 }}>
                <div className="panel-elevated">
                  <div className="kpi-label">Algorithm</div>
                  <div className="mono" style={{ fontWeight: 700, marginTop: 4 }}>{inspected.algorithm}</div>
                  <div style={{ fontSize: 11, color: "var(--text-muted)" }}>{inspected.task_type}</div>
                </div>
                <div className="panel-elevated">
                  <div className="kpi-label">Dataset Reference</div>
                  <div style={{ fontWeight: 700, marginTop: 4 }}>{inspected.datasetName}</div>
                  <div className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                    Target: {inspected.target_column}
                  </div>
                </div>
                <div className="panel-elevated">
                  <div className="kpi-label">Origin &amp; Framework</div>
                  <div style={{ display: "flex", gap: 6, alignItems: "center", marginTop: 4 }}>
                    <StatusBadge label={inspected.origin || "TRAINED"} />
                    <span className="mono" style={{ fontSize: 12 }}>
                      {inspected.framework || "scikit-learn"} {inspected.framework_version || ""}
                    </span>
                  </div>
                  <div style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 2 }}>
                    {inspected.origin === "IMPORTED" ? "External imported artifact" : `Duration: ${inspected.training_duration_ms.toFixed(1)} ms`}
                  </div>
                </div>
                <div className="panel-elevated">
                  <div className="kpi-label">Parent Version</div>
                  <div className="mono" style={{ fontWeight: 700, marginTop: 4 }}>
                    {inspected.parent_version_id ? `v#${inspected.parent_version_id}` : "Baseline Root"}
                  </div>
                  <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                    Trigger: {inspected.trigger_source}
                  </div>
                </div>
              </div>

              <div className="panel-elevated">
                <div className="field-label">Evaluation Metrics</div>
                {Object.entries(inspected.metrics || {}).filter(([, val]) => typeof val === "number").length === 0 ? (
                  <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
                    No evaluation metrics provided (imported model without baseline labels).
                  </div>
                ) : (
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                    {Object.entries(inspected.metrics || {})
                      .filter(([, val]) => typeof val === "number")
                      .map(([k, val]) => (
                        <StatusBadge key={k} label={`${k}: ${Number(val).toFixed(4)}`} tone="badge-info" />
                      ))}
                  </div>
                )}
              </div>

              <div className="panel-elevated">
                <div className="field-label">Input Features ({inspected.feature_columns?.length || 0})</div>
                <div className="mono" style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
                  {(inspected.feature_columns || []).join(", ")}
                </div>
              </div>

              <div style={{ display: "flex", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={loadingShap}
                  onClick={() => handleComputeShap(inspected.id)}
                >
                  {loadingShap ? "Computing SHAP..." : "Compute Global SHAP"}
                </button>
                <Link to="/evolution" className="btn btn-sm">
                  Compare in Evolution Lab <ArrowRight size={13} />
                </Link>
              </div>

              {shapReport && shapReport.model_version_id === inspected.id && (
                <div className="panel-elevated">
                  <div className="field-label">
                    Global SHAP Attributions ({shapReport.explainer} · {shapReport.sample_count} rows)
                  </div>
                  <PlotlyChart
                    data={[
                      {
                        x: shapReport.global_shap.map((s) => s.mean_abs_shap),
                        y: shapReport.global_shap.map((s) => s.feature),
                        type: "bar",
                        orientation: "h",
                        marker: { color: "#0d9488" },
                      },
                    ]}
                    layout={{
                      margin: { l: 110, r: 16, t: 10, b: 34 },
                      yaxis: { autorange: "reversed" },
                      xaxis: { title: "Mean |SHAP|" },
                      showlegend: false,
                    }}
                    height={210}
                  />
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {metricKeys.length > 0 && firstTwo.length >= 2 && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Recent Version Metric Comparison</h2>
              <p className="card-subtitle">Latest two registered model versions side by side</p>
            </div>
          </div>
          <PlotlyChart data={compareTraces} layout={{ barmode: "group" }} height={250} />
        </div>
      )}
    </PageStateGate>
  );
}
