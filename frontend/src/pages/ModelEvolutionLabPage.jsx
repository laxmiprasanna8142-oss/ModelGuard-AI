import React, { useEffect, useState } from "react";
import {
  Award,
  Check,
  ChevronDown,
  ChevronUp,
  FlaskConical,
  Rocket,
  RotateCcw,
  X,
} from "lucide-react";
import { apiClient, extractApiError } from "../api/client";
import PlotlyChart from "../components/PlotlyChart";
import StatusBadge from "../components/StatusBadge";
import { EmptyState, PageStateGate } from "../components/StateBoundary";
import { useApp } from "../context/AppContext";
import { useLiveQuery } from "../hooks/useLiveQuery";

function VersionCard({ title, roleTone, version, datasetMap, isWinner }) {
  if (!version) {
    return (
      <div className="card">
        <div className="card-header">
          <span className={`badge ${roleTone}`}>{title}</span>
        </div>
        <EmptyState
          title={`No ${title.toLowerCase()} selected`}
          description="Select a registered model version to compare."
        />
      </div>
    );
  }
  const m = version.metrics || {};
  const isCls = version.task_type === "classification";
  return (
    <div
      className="card"
      style={{
        borderColor: isWinner ? "var(--success)" : undefined,
      }}
    >
      <div className="card-header">
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 4 }}>
            <span className={`badge ${roleTone}`}>{title}</span>
            <StatusBadge label={version.status} />
            {isWinner && (
              <span className="badge badge-success">
                <Award size={11} /> Better Score
              </span>
            )}
          </div>
          <h2 className="card-title">
            {version.version_tag} — <span className="mono">{version.algorithm}</span>
          </h2>
          <p className="card-subtitle">
            Dataset: {datasetMap[version.dataset_id]?.name || `#${version.dataset_id}`} · Duration:{" "}
            <span className="mono">{version.training_duration_ms.toFixed(1)} ms</span>
          </p>
        </div>
      </div>

      {isCls ? (
        <div className="grid-2" style={{ gap: 10 }}>
          <div className="panel-elevated">
            <div className="kpi-label">Accuracy</div>
            <div className="mono" style={{ fontSize: 18, fontWeight: 700 }}>
              {m.accuracy !== undefined ? Number(m.accuracy).toFixed(4) : "-"}
            </div>
          </div>
          <div className="panel-elevated">
            <div className="kpi-label">Precision</div>
            <div className="mono" style={{ fontSize: 18, fontWeight: 700 }}>
              {m.precision !== undefined ? Number(m.precision).toFixed(4) : "-"}
            </div>
          </div>
          <div className="panel-elevated">
            <div className="kpi-label">Recall</div>
            <div className="mono" style={{ fontSize: 18, fontWeight: 700 }}>
              {m.recall !== undefined ? Number(m.recall).toFixed(4) : "-"}
            </div>
          </div>
          <div className="panel-elevated">
            <div className="kpi-label">F1 Score</div>
            <div className="mono" style={{ fontSize: 18, fontWeight: 700, color: "var(--accent)" }}>
              {m.f1_score !== undefined ? Number(m.f1_score).toFixed(4) : "-"}
            </div>
          </div>
        </div>
      ) : (
        <div className="grid-3" style={{ gap: 10 }}>
          <div className="panel-elevated">
            <div className="kpi-label">MAE</div>
            <div className="mono" style={{ fontSize: 18, fontWeight: 700 }}>
              {m.mae !== undefined ? Number(m.mae).toFixed(4) : "-"}
            </div>
          </div>
          <div className="panel-elevated">
            <div className="kpi-label">RMSE</div>
            <div className="mono" style={{ fontSize: 18, fontWeight: 700 }}>
              {m.rmse !== undefined ? Number(m.rmse).toFixed(4) : "-"}
            </div>
          </div>
          <div className="panel-elevated">
            <div className="kpi-label">R² Score</div>
            <div className="mono" style={{ fontSize: 18, fontWeight: 700, color: "var(--accent)" }}>
              {m.r2_score !== undefined ? Number(m.r2_score).toFixed(4) : "-"}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default function ModelEvolutionLabPage() {
  const { showToast } = useApp();
  const [championId, setChampionId] = useState("");
  const [challengerId, setChallengerId] = useState("");
  const [comparison, setComparison] = useState(null);
  const [showDetails, setShowDetails] = useState(false);
  const [busyAction, setBusyAction] = useState(false);

  const { data, loading, error, reload } = useLiveQuery(async () => {
    const [versionsResp, datasetsResp, depsResp, retrainResp] = await Promise.all([
      apiClient.get("/models/versions"),
      apiClient.get("/datasets").catch(() => ({ data: [] })),
      apiClient.get("/deployments/detailed").catch(() => ({ data: [] })),
      apiClient.get("/retraining?limit=50").catch(() => ({ data: [] })),
    ]);
    return {
      versions: versionsResp.data || [],
      datasets: datasetsResp.data || [],
      deployments: depsResp.data || [],
      retraining: retrainResp.data || [],
    };
  });

  const versions = data?.versions || [];
  const deployments = data?.deployments || [];
  const retraining = data?.retraining || [];
  const datasetMap = Object.fromEntries((data?.datasets || []).map((d) => [d.id, d]));

  const activeDeployment = deployments.find((d) => d.is_active) || null;
  const previousDeployment = deployments.find((d) => !d.is_active) || null;
  const latestRetrainWithChallenger = retraining.find((r) => r.challenger_version_id) || null;

  const resolvedChampionId =
    championId ||
    String(
      latestRetrainWithChallenger?.champion_version_id ||
        activeDeployment?.model_version_id ||
        versions[1]?.id ||
        versions[0]?.id ||
        ""
    );
  const resolvedChallengerId =
    challengerId ||
    String(
      latestRetrainWithChallenger?.challenger_version_id ||
        versions[0]?.id ||
        ""
    );

  const champion = versions.find((v) => String(v.id) === String(resolvedChampionId)) || null;
  const challenger = versions.find((v) => String(v.id) === String(resolvedChallengerId)) || null;

  useEffect(() => {
    if (!champion || !challenger || champion.id === challenger.id) {
      setComparison(null);
      return;
    }
    let cancelled = false;
    apiClient
      .get(`/models/versions/compare?champion_id=${champion.id}&challenger_id=${challenger.id}`)
      .then((resp) => {
        if (!cancelled) setComparison(resp.data);
      })
      .catch(() => {
        if (!cancelled) setComparison(null);
      });
    return () => {
      cancelled = true;
    };
  }, [champion?.id, challenger?.id]);

  // Check if backend allows promote / reject / rollback
  const awaitingJob = retraining.find(
    (r) =>
      r.status === "AWAITING_APPROVAL" &&
      String(r.challenger_version_id) === String(challenger?.id)
  );
  const gatePassed = !comparison || Boolean(comparison.passed_gate);
  const canPromote =
    Boolean(challenger) &&
    challenger.status !== "Rejected" &&
    String(challenger.id) !== String(activeDeployment?.model_version_id) &&
    gatePassed;
  const canReject = Boolean(awaitingJob);
  const canRollback = Boolean(previousDeployment);

  const handlePromote = async () => {
    if (!canPromote) return;
    setBusyAction(true);
    try {
      if (awaitingJob) {
        await apiClient.post(`/retraining/${awaitingJob.id}/approve`);
        showToast(`Approved and promoted ${challenger.version_tag} (Job #${awaitingJob.id}).`, "success");
      } else {
        await apiClient.post("/deployments/deploy", {
          model_version_id: challenger.id,
          notes: `Promoted from Model Evolution Lab vs ${champion?.version_tag || "baseline"}`,
        });
        showToast(`Promoted ${challenger.version_tag} to active production.`, "success");
      }
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Promotion failed."), "warning");
    } finally {
      setBusyAction(false);
    }
  };

  const handleReject = async () => {
    if (!awaitingJob) return;
    setBusyAction(true);
    try {
      await apiClient.post(`/retraining/${awaitingJob.id}/reject`);
      showToast(`Rejected challenger ${challenger?.version_tag}. Champion preserved.`, "info");
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Rejection failed."), "warning");
    } finally {
      setBusyAction(false);
    }
  };

  const handleRollback = async () => {
    if (!previousDeployment) return;
    setBusyAction(true);
    try {
      await apiClient.post(`/deployments/rollback/${previousDeployment.id}`);
      showToast(
        `Rolled back production deployment to ${previousDeployment.version_tag}.`,
        "success"
      );
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Rollback failed."), "warning");
    } finally {
      setBusyAction(false);
    }
  };

  const timelineVersions = [...versions].reverse();
  const metricKeys =
    champion?.metrics && challenger?.metrics
      ? Object.keys(champion.metrics).filter(
          (k) => typeof champion.metrics[k] === "number" && typeof challenger.metrics[k] === "number"
        )
      : [];

  return (
    <PageStateGate
      sectionName="Model Evolution Lab"
      liveLoading={loading}
      liveError={error}
      onRetryLive={reload}
      emptyTitle="No model versions available to compare"
      emptyDescription="Train at least two model versions or execute retraining to compare Champion vs Challenger."
    >
      {/* Version Selectors & Guarded Action Bar */}
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Champion vs. Challenger Evaluation Gate</h2>
            <p className="card-subtitle">
              Side-by-side metric comparison with backend-enforced promotion, rejection, and rollback guards
            </p>
          </div>
          <FlaskConical size={18} style={{ color: "var(--accent)" }} />
        </div>

        <div className="grid-2" style={{ gap: 12, marginBottom: 14 }}>
          <div>
            <label className="field-label" htmlFor="champ-sel">Champion Model (Baseline / Active)</label>
            <select
              id="champ-sel"
              className="select"
              value={resolvedChampionId}
              onChange={(e) => setChampionId(e.target.value)}
            >
              {versions.map((v) => (
                <option key={v.id} value={v.id}>
                  #{v.id} {v.version_tag} — {v.algorithm} ({v.primary_metric_name}:{" "}
                  {v.primary_metric_value !== null && v.primary_metric_value !== undefined
                    ? v.primary_metric_value.toFixed(4)
                    : "N/A"}
                  ) [{v.status}]
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="field-label" htmlFor="chal-sel">Challenger Model (Candidate)</label>
            <select
              id="chal-sel"
              className="select"
              value={resolvedChallengerId}
              onChange={(e) => setChallengerId(e.target.value)}
            >
              {versions.map((v) => (
                <option key={v.id} value={v.id}>
                  #{v.id} {v.version_tag} — {v.algorithm} ({v.primary_metric_name}:{" "}
                  {v.primary_metric_value !== null && v.primary_metric_value !== undefined
                    ? v.primary_metric_value.toFixed(4)
                    : "N/A"}
                  ) [{v.status}]
                </option>
              ))}
            </select>
          </div>
        </div>

        {comparison && (
          <div
            className={`banner ${comparison.passed_gate ? "banner-success" : "banner-warning"}`}
            style={{ marginBottom: 14 }}
          >
            <div>
              <strong>Gate Verdict:</strong>{" "}
              {comparison.passed_gate
                ? `Challenger (${comparison.challenger_version}) meets or beats Champion (${comparison.champion_version}) on ${comparison.metric_name} (${comparison.challenger_value !== null && comparison.challenger_value !== undefined ? Number(comparison.challenger_value).toFixed(4) : "N/A"} vs ${comparison.champion_value !== null && comparison.champion_value !== undefined ? Number(comparison.champion_value).toFixed(4) : "N/A"}).`
                : comparison.rejection_reason ||
                  comparison.note ||
                  `Champion (${comparison.champion_version}) outperforms Challenger (${comparison.challenger_version}).`}
            </div>
            <StatusBadge
              label={comparison.passed_gate ? "GATE PASSED" : "GATE FAILED"}
              tone={comparison.passed_gate ? "badge-success" : "badge-danger"}
            />
          </div>
        )}

        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <button
            type="button"
            className="btn btn-primary"
            disabled={!canPromote || busyAction}
            onClick={handlePromote}
            title={
              canPromote
                ? "Promote challenger to production"
                : !gatePassed
                  ? "Blocked: Challenger failed evaluation gate against Champion"
                  : "Challenger is already deployed or rejected"
            }
          >
            <Rocket size={14} /> Promote Candidate
          </button>

          <button
            type="button"
            className="btn btn-danger"
            disabled={!canReject || busyAction}
            onClick={handleReject}
            title={
              canReject
                ? `Reject awaiting Retraining Job #${awaitingJob.id}`
                : "Enabled when a candidate is awaiting manual approval"
            }
          >
            <X size={14} /> Reject Candidate
          </button>

          <button
            type="button"
            className="btn"
            onClick={() => setShowDetails((prev) => !prev)}
            disabled={!champion && !challenger}
          >
            {showDetails ? <ChevronUp size={14} /> : <ChevronDown size={14} />} View Model Details
          </button>

          <button
            type="button"
            className="btn"
            disabled={!canRollback || busyAction}
            onClick={handleRollback}
            title={
              canRollback
                ? `Roll back to ${previousDeployment.version_tag}`
                : "No prior deployment target available"
            }
          >
            <RotateCcw size={14} /> Roll Back to Previous Version
          </button>
        </div>
      </div>

      {/* Side-by-Side Champion vs Challenger Comparison */}
      <div className="grid-2">
        <VersionCard
          title="CHAMPION"
          roleTone="badge-info"
          version={champion}
          datasetMap={datasetMap}
          isWinner={Boolean(comparison && !comparison.passed_gate)}
        />
        <VersionCard
          title="CHALLENGER"
          roleTone="badge-violet"
          version={challenger}
          datasetMap={datasetMap}
          isWinner={Boolean(comparison && comparison.passed_gate)}
        />
      </div>

      {/* Expandable Model Details Drawer */}
      {showDetails && (champion || challenger) && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Schema, Hyperparameters &amp; Gate Evidence</h2>
              <p className="card-subtitle">Detailed comparison metadata returned by backend</p>
            </div>
          </div>
          <div className="grid-2">
            {[
              { label: "Champion Spec", v: champion },
              { label: "Challenger Spec", v: challenger },
            ].map(
              (item) =>
                item.v && (
                  <pre
                    key={item.label}
                    className="sub-surface mono"
                    style={{ margin: 0, fontSize: 11.5, overflowX: "auto" }}
                  >
                    {JSON.stringify(
                      {
                        role: item.label,
                        id: item.v.id,
                        version_tag: item.v.version_tag,
                        algorithm: item.v.algorithm,
                        hyperparameters: item.v.hyperparameters,
                        features: item.v.feature_columns,
                        target: item.v.target_column,
                        checksum: item.v.artifact_checksum?.slice(0, 16),
                      },
                      null,
                      2
                    )}
                  </pre>
                )
            )}
          </div>
        </div>
      )}

      {/* Comparison Bar Chart & Model Version Timeline */}
      <div className="grid-split-ops">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Metric-by-Metric Comparison</h2>
              <p className="card-subtitle">Normalized evaluation comparison</p>
            </div>
          </div>
          {metricKeys.length === 0 ? (
            <EmptyState
              title="Select two distinct versions"
              description="Choose different Champion and Challenger versions above to visualize side-by-side metrics."
            />
          ) : (
            <PlotlyChart
              data={[
                {
                  x: metricKeys,
                  y: metricKeys.map((k) => champion.metrics[k]),
                  type: "bar",
                  name: `Champion (${champion.version_tag})`,
                  marker: { color: "#3b82f6" },
                },
                {
                  x: metricKeys,
                  y: metricKeys.map((k) => challenger.metrics[k]),
                  type: "bar",
                  name: `Challenger (${challenger.version_tag})`,
                  marker: { color: "#7c3aed" },
                },
              ]}
              layout={{ barmode: "group" }}
              height={265}
            />
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Model Version Timeline</h2>
              <p className="card-subtitle">Click a version node to inspect as Challenger</p>
            </div>
          </div>
          {timelineVersions.length === 0 ? (
            <EmptyState title="No versions yet" description="Train models to build lineage." />
          ) : (
            <div className="timeline">
              {timelineVersions.map((v) => {
                const isChamp = String(v.id) === String(champion?.id);
                const isChal = String(v.id) === String(challenger?.id);
                return (
                  <div
                    key={v.id}
                    className={`timeline-item ${isChal || isChamp ? "selected" : ""}`}
                    onClick={() => setChallengerId(String(v.id))}
                  >
                    <div style={{ flex: 1 }}>
                      <div style={{ display: "flex", justifyContent: "space-between", gap: 8, marginBottom: 3 }}>
                        <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                          <strong className="mono">{v.version_tag}</strong>
                          <StatusBadge label={v.status} />
                          {isChamp && <span className="badge badge-info">Champion</span>}
                          {isChal && <span className="badge badge-violet">Challenger</span>}
                        </div>
                        <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                          {new Date(v.created_at).toLocaleString()}
                        </span>
                      </div>
                      <div style={{ fontSize: 12.5 }}>
                        <span className="mono">{v.algorithm}</span> · {v.primary_metric_name} ={" "}
                        <strong className="mono">
                          {v.primary_metric_value !== null && v.primary_metric_value !== undefined
                            ? v.primary_metric_value.toFixed(4)
                            : "N/A"}
                        </strong>{" "}
                        ·{" "}
                        <span style={{ color: "var(--text-muted)" }}>trigger: {v.trigger_source}</span>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </PageStateGate>
  );
}
