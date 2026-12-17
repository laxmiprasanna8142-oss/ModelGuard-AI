import React, { useState } from "react";
import { Download, FileBarChart2, FileText } from "lucide-react";
import { apiClient, extractApiError } from "../api/client";
import MetricCard from "../components/MetricCard";
import StatusBadge from "../components/StatusBadge";
import { EmptyState, PageStateGate } from "../components/StateBoundary";
import { useApp } from "../context/AppContext";
import { useLiveQuery } from "../hooks/useLiveQuery";

export default function ReportsPage() {
  const { showToast } = useApp();
  const [selectedId, setSelectedId] = useState(null);
  const [selectedModelId, setSelectedModelId] = useState("");
  const [downloadingPdf, setDownloadingPdf] = useState(false);

  const { data, loading, error, reload } = useLiveQuery(async () => {
    const [reportsResp, modelsResp, versionsResp] = await Promise.all([
      apiClient.get("/reports"),
      apiClient.get("/models"),
      apiClient.get("/models/versions").catch(() => ({ data: [] })),
    ]);
    return {
      reports: reportsResp.data || [],
      models: modelsResp.data || [],
      versions: versionsResp.data || [],
    };
  });

  const reports = data?.reports || [];
  const models = data?.models || [];
  const versions = data?.versions || [];
  const modelMap = Object.fromEntries(models.map((m) => [m.id, m]));
  const versionMap = Object.fromEntries(versions.map((v) => [v.id, v]));

  const selectedReport =
    reports.find((r) => r.id === selectedId) || reports[0] || null;

  const handleDownloadPdf = async (overrideModelId = null) => {
    const targetId = overrideModelId !== null ? overrideModelId : selectedModelId;
    setDownloadingPdf(true);
    try {
      const qs = targetId ? `?model_id=${targetId}` : "";
      const resp = await apiClient.get(`/reports/pdf${qs}`, {
        responseType: "blob",
      });
      const url = URL.createObjectURL(resp.data);
      const link = document.createElement("a");
      link.href = url;
      link.download = targetId
        ? `modelguard_report_model_${targetId}.pdf`
        : "modelguard_full_report.pdf";
      link.click();
      URL.revokeObjectURL(url);
      showToast("Comprehensive PDF report generated and downloaded.", "success");
    } catch (err) {
      showToast(extractApiError(err, "PDF generation failed."), "warning");
    } finally {
      setDownloadingPdf(false);
    }
  };

  const handleDownloadJson = async (reportId) => {
    try {
      const resp = await apiClient.get(`/reports/${reportId}/download`, {
        responseType: "blob",
      });
      const url = URL.createObjectURL(resp.data);
      const link = document.createElement("a");
      link.href = url;
      link.download = `drift_report_${reportId}.json`;
      link.click();
      URL.revokeObjectURL(url);
      showToast(`Downloaded drift_report_${reportId}.json`, "success");
    } catch (err) {
      showToast(extractApiError(err, "Download failed."), "warning");
    }
  };

  const handleDownloadCsv = async (reportType) => {
    try {
      const qs = selectedModelId
        ? `?report_type=${reportType}&model_id=${selectedModelId}`
        : `?report_type=${reportType}`;
      const resp = await apiClient.get(`/reports/csv${qs}`, {
        responseType: "blob",
      });
      const url = URL.createObjectURL(resp.data);
      const link = document.createElement("a");
      link.href = url;
      link.download = `modelguard_${reportType}_report.csv`;
      link.click();
      URL.revokeObjectURL(url);
      showToast(`Exported ${reportType} monitoring CSV report.`, "success");
    } catch (err) {
      showToast(extractApiError(err, "CSV export failed."), "warning");
    }
  };

  return (
    <PageStateGate
      sectionName="Reports"
      liveLoading={loading}
      liveError={error}
      onRetryLive={reload}
      emptyTitle="No reports available yet"
      emptyDescription="Generate a comprehensive PDF audit report or run drift analysis to populate the library."
    >
      <div className="grid-kpi">
        <MetricCard
          label="PDF Audit Templates"
          value={models.length + 1}
          footnote="Platform-wide + per-model"
          icon={FileText}
          tone="accent"
        />
        <MetricCard
          label="Drift JSON Snapshots"
          value={reports.length}
          footnote="Evidently + PSI telemetry"
          icon={FileBarChart2}
          tone="info"
        />
        <MetricCard
          label="Drifted Reports"
          value={reports.filter((r) => r.dataset_drift_detected).length}
          footnote="Critical or multi-feature shift"
          tone="warning"
        />
      </div>

      {/* Report Library Table (PDF Audit + Drift Telemetry) */}
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Report Library</h2>
            <p className="card-subtitle">
              Download executive MLOps PDF audit packages or inspect structured Evidently + PSI snapshots
            </p>
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            <select
              className="select select-inline"
              value={selectedModelId}
              onChange={(e) => setSelectedModelId(e.target.value)}
              aria-label="Filter PDF report by model"
            >
              <option value="">All Registered Models (Platform Report)</option>
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  Model #{m.id}: {m.name} ({m.task_type})
                </option>
              ))}
            </select>

            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={() => handleDownloadPdf()}
              disabled={downloadingPdf}
            >
              <Download size={13} />
              <span>{downloadingPdf ? "Generating PDF..." : "Download PDF Audit"}</span>
            </button>

            <button
              type="button"
              className="btn btn-sm"
              onClick={() => handleDownloadCsv("overview")}
            >
              <Download size={13} /> Models CSV
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => handleDownloadCsv("drift")}
            >
              <Download size={13} /> Drift CSV
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => handleDownloadCsv("predictions")}
            >
              <Download size={13} /> Predictions CSV
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => handleDownloadCsv("alerts")}
            >
              <Download size={13} /> Incidents CSV
            </button>
          </div>
        </div>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Report Name</th>
                <th>Model</th>
                <th>Generation Date</th>
                <th>Report Type</th>
                <th>Status</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td style={{ fontWeight: 600 }}>Full Platform Governance &amp; Audit Report</td>
                <td>All Models ({models.length})</td>
                <td className="mono">On-Demand (Live DB)</td>
                <td>
                  <span className="badge badge-violet">PDF Audit Report</span>
                </td>
                <td>
                  <StatusBadge label="Ready" tone="badge-success" />
                </td>
                <td>
                  <button
                    type="button"
                    className="btn btn-sm btn-primary"
                    onClick={() => handleDownloadPdf("")}
                    disabled={downloadingPdf}
                  >
                    <Download size={12} /> PDF
                  </button>
                </td>
              </tr>

              {models.map((m) => (
                <tr key={`pdf-model-${m.id}`}>
                  <td style={{ fontWeight: 600 }}>{m.name} Lifecycle &amp; Health Audit</td>
                  <td className="mono">
                    {m.name} (#{m.id})
                  </td>
                  <td className="mono">On-Demand (Live DB)</td>
                  <td>
                    <span className="badge badge-violet">Model PDF Audit</span>
                  </td>
                  <td>
                    <StatusBadge label={m.task_type} tone="badge-info" />
                  </td>
                  <td>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => handleDownloadPdf(String(m.id))}
                      disabled={downloadingPdf}
                    >
                      <Download size={12} /> PDF
                    </button>
                  </td>
                </tr>
              ))}

              {reports.map((rep) => {
                const ver = versionMap[rep.model_version_id];
                const mod = ver ? modelMap[ver.model_id] : null;
                return (
                  <tr
                    key={`drift-${rep.id}`}
                    className={selectedReport?.id === rep.id ? "selected-row" : ""}
                    onClick={() => setSelectedId(rep.id)}
                    style={{ cursor: "pointer" }}
                  >
                    <td style={{ fontWeight: 600 }}>
                      Drift Telemetry Snapshot #{rep.id}
                    </td>
                    <td className="mono">
                      {mod ? `${mod.name} (${ver.version_tag})` : `Version #${rep.model_version_id}`}
                    </td>
                    <td className="mono">{new Date(rep.created_at).toLocaleString()}</td>
                    <td>
                      <span className="badge badge-info">Evidently + PSI JSON</span>
                    </td>
                    <td>
                      <StatusBadge
                        label={rep.dataset_drift_detected ? "Drift Detected" : "No Drift"}
                        tone={rep.dataset_drift_detected ? "badge-danger" : "badge-success"}
                      />
                    </td>
                    <td>
                      <div style={{ display: "flex", gap: 6 }}>
                        <button
                          type="button"
                          className={`btn btn-sm ${selectedReport?.id === rep.id ? "btn-primary" : ""}`}
                          onClick={(e) => {
                            e.stopPropagation();
                            setSelectedId(rep.id);
                          }}
                        >
                          Inspect
                        </button>
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={(e) => {
                            e.stopPropagation();
                            handleDownloadJson(rep.id);
                          }}
                        >
                          <Download size={12} /> JSON
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* JSON Report Inspector */}
      {selectedReport ? (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">
                Report Payload Inspector: Snapshot #{selectedReport.id}
              </h2>
              <p className="card-subtitle">
                Max PSI {Number(selectedReport.max_psi).toFixed(3)} ·{" "}
                {selectedReport.drifted_columns_count}/{selectedReport.total_columns_count} drifted columns
              </p>
            </div>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => handleDownloadJson(selectedReport.id)}
            >
              <Download size={13} /> Download JSON
            </button>
          </div>
          <pre
            className="sub-surface mono"
            style={{
              margin: 0,
              fontSize: 11.5,
              maxHeight: 360,
              overflow: "auto",
            }}
          >
            {JSON.stringify(selectedReport, null, 2)}
          </pre>
        </div>
      ) : (
        <EmptyState
          title="No JSON drift snapshots archived yet"
          description="Run drift checks in Drift Intelligence Studio to inspect structured JSON telemetry here."
        />
      )}
    </PageStateGate>
  );
}
