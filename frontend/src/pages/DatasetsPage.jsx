import React, { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowRight,
  CheckCircle2,
  Database,
  FileSpreadsheet,
  Sliders,
  Target,
  UploadCloud,
} from "lucide-react";
import { apiClient, extractApiError } from "../api/client";
import MetricCard from "../components/MetricCard";
import StatusBadge from "../components/StatusBadge";
import { EmptyState, PageStateGate } from "../components/StateBoundary";
import { useApp } from "../context/AppContext";
import { useLiveQuery } from "../hooks/useLiveQuery";

export default function DatasetsPage() {
  const { showToast } = useApp();
  const fileInputRef = useRef(null);

  const [selectedId, setSelectedId] = useState(null);
  const [activeTab, setActiveTab] = useState("preview");
  const [dragging, setDragging] = useState(false);

  const [uploadName, setUploadName] = useState("");
  const [selectedFile, setSelectedFile] = useState(null);
  const [uploading, setUploading] = useState(false);

  const [targetCol, setTargetCol] = useState("");
  const [taskType, setTaskType] = useState("");
  const [targetValidation, setTargetValidation] = useState(null);
  const [savingTarget, setSavingTarget] = useState(false);

  const [selectedFeatures, setSelectedFeatures] = useState([]);
  const [removeDuplicates, setRemoveDuplicates] = useState(true);
  const [missingNumeric, setMissingNumeric] = useState("median");
  const [missingCategorical, setMissingCategorical] = useState("most_frequent");
  const [scalingStrategy, setScalingStrategy] = useState("standard");
  const [encodingStrategy, setEncodingStrategy] = useState("onehot");
  const [outlierStrategy, setOutlierStrategy] = useState("none");
  const [trainRatio, setTrainRatio] = useState(0.7);
  const [valRatio, setValRatio] = useState(0.15);
  const [testRatio, setTestRatio] = useState(0.15);
  const [splitStrategy, setSplitStrategy] = useState("auto");
  const [timeColumn, setTimeColumn] = useState("");
  const [stratify, setStratify] = useState(true);
  const [preprocessing, setPreprocessing] = useState(false);

  const { data: liveDatasets, loading, error, reload } = useLiveQuery(async () => {
    const resp = await apiClient.get("/datasets");
    return resp.data || [];
  });

  const activeId = selectedId || liveDatasets?.[0]?.id;

  const { data: liveDetail, reload: reloadDetail } = useLiveQuery(
    async () => {
      if (!activeId) return null;
      const resp = await apiClient.get(`/datasets/${activeId}`);
      return resp.data;
    },
    [activeId]
  );

  useEffect(() => {
    if (!liveDetail) return;
    const cols = (liveDetail.columns || []).map((c) => c.column_name);
    const currentTarget = liveDetail.target_column || "";
    setTargetCol(currentTarget);
    setTaskType(liveDetail.task_type || "");
    const savedFeatures = liveDetail.preprocessing_config?.selected_features;
    if (savedFeatures && savedFeatures.length > 0) {
      setSelectedFeatures(savedFeatures);
    } else {
      setSelectedFeatures(cols.filter((c) => c !== currentTarget));
    }
  }, [liveDetail]);

  const acceptFile = (file) => {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".csv")) {
      showToast("Only CSV (.csv) files are supported.", "warning");
      return;
    }
    setSelectedFile(file);
    if (!uploadName) {
      setUploadName(file.name.replace(/\.csv$/i, ""));
    }
  };

  const handleUpload = async (e) => {
    e.preventDefault();
    if (!selectedFile) {
      showToast("Drop or choose a .csv dataset file first.", "warning");
      return;
    }

    setUploading(true);
    try {
      const formData = new FormData();
      formData.append("file", selectedFile);
      formData.append("name", uploadName || selectedFile.name.replace(/\.csv$/i, ""));

      const resp = await apiClient.post("/datasets/upload", formData);
      showToast(
        `Ingested "${resp.data.name}" (${resp.data.row_count} rows). Validate target column next.`,
        "success"
      );
      setUploadName("");
      setSelectedFile(null);
      setTargetValidation(null);
      setSelectedId(resp.data.id);
      setActiveTab("preprocess");
      reload();
    } catch (err) {
      showToast(extractApiError(err, "Upload failed."), "warning");
    } finally {
      setUploading(false);
    }
  };

  const handleValidateTarget = async () => {
    if (!activeId || !targetCol) {
      showToast("Choose a target column first.", "warning");
      return;
    }
    setSavingTarget(true);
    try {
      const resp = await apiClient.post(`/datasets/${activeId}/target`, {
        target_column: targetCol,
        task_type: taskType || null,
      });
      setTargetValidation(resp.data.validation);
      setTaskType(resp.data.validation.task_type);
      setSelectedFeatures(
        (resp.data.dataset.columns || [])
          .map((c) => c.column_name)
          .filter((c) => c !== targetCol)
      );
      showToast(
        `Target "${targetCol}" validated (${resp.data.validation.task_type}).`,
        "success"
      );
      reload();
      reloadDetail();
    } catch (err) {
      showToast(extractApiError(err, "Target validation failed."), "warning");
    } finally {
      setSavingTarget(false);
    }
  };

  const handleToggleFeature = (colName) => {
    setSelectedFeatures((prev) =>
      prev.includes(colName) ? prev.filter((c) => c !== colName) : [...prev, colName]
    );
  };

  const handlePreprocess = async (e) => {
    e.preventDefault();
    if (!targetCol) {
      showToast("Select and validate a target column before preprocessing.", "warning");
      return;
    }
    if (Math.abs(Number(trainRatio) + Number(valRatio) + Number(testRatio) - 1.0) > 0.01) {
      showToast("Train + Validation + Test ratios must sum to 1.0.", "warning");
      return;
    }

    setPreprocessing(true);
    try {
      await apiClient.post(`/datasets/${activeId}/preprocess`, {
        target_column: targetCol,
        task_type: taskType || null,
        selected_features: selectedFeatures,
        remove_duplicates: removeDuplicates,
        missing_numeric_strategy: missingNumeric,
        missing_categorical_strategy: missingCategorical,
        scaling_strategy: scalingStrategy,
        encoding_strategy: encodingStrategy,
        outlier_strategy: outlierStrategy,
        split_strategy: splitStrategy,
        time_column: timeColumn || null,
        train_ratio: Number(trainRatio),
        val_ratio: Number(valRatio),
        test_ratio: Number(testRatio),
        stratify,
      });
      showToast("Preprocessing and leakage-free train/val/test splitting completed.", "success");
      reload();
      reloadDetail();
    } catch (err) {
      showToast(extractApiError(err, "Preprocessing failed."), "warning");
    } finally {
      setPreprocessing(false);
    }
  };

  const datasets = liveDatasets || [];
  const quality = liveDetail?.quality_report || {};
  const previewRows = liveDetail?.preview_rows || [];
  const previewHeaders = previewRows[0] ? Object.keys(previewRows[0]) : [];
  const prepSummary = liveDetail?.preprocessing_summary;
  const allColumns = (liveDetail?.columns || []).map((c) => c.column_name);

  return (
    <PageStateGate
      sectionName="Datasets"
      liveLoading={loading}
      liveError={error}
      onRetryLive={reload}
      emptyTitle="No datasets uploaded yet"
      emptyDescription="Drag and drop a CSV dataset to profile data quality, validate a target, and generate splits."
    >
      {/* Top Workspace: Dataset Catalog + Drag-and-Drop Ingestion */}
      <div className="grid-asymmetric">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Dataset Catalog</h2>
              <p className="card-subtitle">
                Select a dataset to inspect schema, data quality, target, and preprocessing splits
              </p>
            </div>
            <StatusBadge label={`${datasets.length} dataset(s)`} tone="badge-info" />
          </div>

          {datasets.length === 0 ? (
            <EmptyState
              title="No datasets uploaded yet"
              description="Drop a CSV file in the ingestion studio on the right to start."
            />
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Dataset</th>
                    <th>Target</th>
                    <th>Task</th>
                    <th>Shape</th>
                    <th>Missing</th>
                    <th>Stage</th>
                    <th>Inspect</th>
                  </tr>
                </thead>
                <tbody>
                  {datasets.map((ds) => (
                    <tr
                      key={ds.id}
                      className={ds.id === activeId ? "selected-row" : ""}
                      onClick={() => setSelectedId(ds.id)}
                      style={{ cursor: "pointer" }}
                    >
                      <td>
                        <div className="mono" style={{ fontWeight: 600 }}>
                          {ds.name}
                        </div>
                        <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                          {ds.filename}
                        </div>
                      </td>
                      <td className="mono">{ds.target_column || "Unset"}</td>
                      <td>{ds.task_type || "Pending"}</td>
                      <td className="mono">{ds.row_count.toLocaleString()} rows</td>
                      <td className="mono">{(ds.missing_rate * 100).toFixed(2)}%</td>
                      <td>
                        <StatusBadge
                          label={ds.preprocessing_status}
                          tone={
                            ds.preprocessing_status === "PREPROCESSED"
                              ? "badge-success"
                              : "badge-info"
                          }
                        />
                      </td>
                      <td>
                        <button
                          type="button"
                          className={`btn btn-sm ${ds.id === activeId ? "btn-primary" : ""}`}
                          onClick={(e) => {
                            e.stopPropagation();
                            setSelectedId(ds.id);
                          }}
                        >
                          {ds.id === activeId ? "Selected" : "Inspect"}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <form className="card" onSubmit={handleUpload}>
          <div className="card-header">
            <div>
              <h2 className="card-title">CSV Dataset Ingestion</h2>
              <p className="card-subtitle">Automated Pandas schema &amp; quality inspection (max 50 MB)</p>
            </div>
            <Database size={17} style={{ color: "var(--accent)" }} />
          </div>

          <div style={{ display: "grid", gap: 12 }}>
            <div
              className={`dropzone ${dragging ? "dragging" : ""}`}
              role="button"
              tabIndex={0}
              onClick={() => fileInputRef.current?.click()}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") fileInputRef.current?.click();
              }}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                acceptFile(e.dataTransfer.files?.[0]);
              }}
            >
              <UploadCloud size={26} style={{ color: "var(--accent)" }} />
              {selectedFile ? (
                <>
                  <div style={{ fontWeight: 600, display: "flex", alignItems: "center", gap: 6 }}>
                    <FileSpreadsheet size={15} style={{ color: "var(--success)" }} />
                    <span className="mono">{selectedFile.name}</span>
                  </div>
                  <div className="mono" style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                    {(selectedFile.size / 1024).toFixed(1)} KB · Click or drop to replace
                  </div>
                </>
              ) : (
                <>
                  <div style={{ fontWeight: 600 }}>Drag &amp; drop CSV file here</div>
                  <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
                    or click to browse local filesystem (.csv)
                  </div>
                </>
              )}
              <input
                ref={fileInputRef}
                id="ds-file"
                type="file"
                accept=".csv"
                style={{ display: "none" }}
                onChange={(e) => acceptFile(e.target.files?.[0])}
              />
            </div>

            <div>
              <label className="field-label" htmlFor="ds-name">
                Dataset Identifier
              </label>
              <input
                id="ds-name"
                className="input"
                value={uploadName}
                onChange={(e) => setUploadName(e.target.value)}
                placeholder="customer_credit_assessment"
              />
            </div>

            <button type="submit" className="btn btn-primary" disabled={uploading}>
              <UploadCloud size={15} />
              <span>{uploading ? "Uploading & Profiling..." : "Upload & Profile Dataset"}</span>
            </button>
          </div>
        </form>
      </div>

      {/* Selected Dataset Workspace */}
      {liveDetail && (
        <>
          <div className="grid-kpi">
            <MetricCard
              label="Dataset Shape"
              value={`${liveDetail.row_count.toLocaleString()} × ${(liveDetail.columns || []).length}`}
              footnote={`${quality.numeric_columns?.length || 0} numeric · ${quality.categorical_columns?.length || 0} categorical`}
              icon={Database}
              tone="accent"
            />
            <MetricCard
              label="Missing Values"
              value={quality.total_missing ?? 0}
              footnote={`${(liveDetail.missing_rate * 100).toFixed(2)}% overall missing rate`}
              tone={liveDetail.missing_rate > 0.05 ? "warning" : "success"}
            />
            <MetricCard
              label="Duplicate Rows"
              value={liveDetail.duplicate_count}
              footnote={`${quality.duplicate_pct ?? 0}% of total rows`}
              tone={liveDetail.duplicate_count > 0 ? "warning" : "info"}
            />
            <MetricCard
              label="Target Column"
              value={liveDetail.target_column || "Unset"}
              footnote={liveDetail.task_type ? `Task: ${liveDetail.task_type}` : "Requires target validation"}
              icon={Target}
              tone={liveDetail.target_column ? "success" : "warning"}
            />
          </div>

          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">
                  Dataset Workbench: <span className="mono">{liveDetail.name}</span>
                </h3>
                <p className="card-subtitle">
                  {liveDetail.invalid_value_count} invalid/sentinel cells detected
                </p>
              </div>
              <div className="tab-bar" role="tablist">
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeTab === "preview"}
                  className={`tab-btn ${activeTab === "preview" ? "active" : ""}`}
                  onClick={() => setActiveTab("preview")}
                >
                  Data Preview ({previewRows.length})
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeTab === "schema"}
                  className={`tab-btn ${activeTab === "schema" ? "active" : ""}`}
                  onClick={() => setActiveTab("schema")}
                >
                  Schema &amp; Quality ({allColumns.length})
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeTab === "preprocess"}
                  className={`tab-btn ${activeTab === "preprocess" ? "active" : ""}`}
                  onClick={() => setActiveTab("preprocess")}
                >
                  Target &amp; Preprocessing
                </button>
              </div>
            </div>

            {activeTab === "preview" && (
              previewRows.length === 0 ? (
                <EmptyState title="Preview unavailable" description="No sample rows returned." />
              ) : (
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        {previewHeaders.map((h) => (
                          <th key={h}>{h}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {previewRows.map((row, idx) => (
                        <tr key={idx}>
                          {previewHeaders.map((h) => (
                            <td key={h} className="mono">
                              {row[h] === null || row[h] === undefined ? (
                                <span style={{ color: "var(--warning)" }}>null</span>
                              ) : (
                                String(row[h])
                              )}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )
            )}

            {activeTab === "schema" && (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Column</th>
                      <th>Type</th>
                      <th>Role</th>
                      <th>Missing</th>
                      <th>Unique</th>
                      <th>Descriptive Summary</th>
                      <th>Outliers (IQR / Z)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(liveDetail.columns || []).map((col) => {
                      const out = quality.outlier_summary?.[col.column_name];
                      return (
                        <tr key={col.id}>
                          <td className="mono" style={{ fontWeight: 600 }}>
                            {col.column_name}
                          </td>
                          <td className="mono">{col.dtype}</td>
                          <td>
                            <StatusBadge
                              label={col.role}
                              tone={col.role === "target" ? "badge-warning" : "badge-neutral"}
                            />
                          </td>
                          <td className="mono">{col.missing_count}</td>
                          <td className="mono">{col.unique_count}</td>
                          <td className="mono" style={{ fontSize: 11.5 }}>
                            {col.stats?.type === "numeric"
                              ? `mean=${col.stats.mean} std=${col.stats.std} [${col.stats.min}..${col.stats.max}]`
                              : `top=${col.stats?.top ?? "-"} (${col.stats?.freq ?? 0})`}
                          </td>
                          <td className="mono">
                            {out ? `${out.iqr_outliers} / ${out.zscore_outliers}` : "-"}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}

            {activeTab === "preprocess" && (
              <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
                <div className="grid-split-ops">
                  <div className="panel-elevated" style={{ display: "grid", gap: 12, alignContent: "start" }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <strong>1. Target Column &amp; Task Detection</strong>
                      <Target size={16} style={{ color: "var(--accent)" }} />
                    </div>
                    <div>
                      <label className="field-label" htmlFor="sel-target">Target Column</label>
                      <select
                        id="sel-target"
                        className="select"
                        value={targetCol}
                        onChange={(e) => setTargetCol(e.target.value)}
                      >
                        <option value="">-- Choose target column --</option>
                        {allColumns.map((col) => (
                          <option key={col} value={col}>
                            {col}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="field-label" htmlFor="sel-task">Problem Type</label>
                      <select
                        id="sel-task"
                        className="select"
                        value={taskType}
                        onChange={(e) => setTaskType(e.target.value)}
                      >
                        <option value="">Auto-detect &amp; validate</option>
                        <option value="classification">Classification</option>
                        <option value="regression">Regression</option>
                      </select>
                    </div>
                    <button
                      type="button"
                      className="btn btn-primary"
                      onClick={handleValidateTarget}
                      disabled={savingTarget}
                    >
                      <CheckCircle2 size={14} />
                      <span>{savingTarget ? "Validating..." : "Validate & Set Target"}</span>
                    </button>

                    {targetValidation && (
                      <div className="banner">
                        <div>
                          <strong>Validated:</strong> <code>{targetValidation.target_column}</code> &rarr;{" "}
                          <strong>{targetValidation.task_type}</strong> ({targetValidation.unique_target_values} classes/values)
                        </div>
                      </div>
                    )}
                  </div>

                  <form onSubmit={handlePreprocess} className="panel-elevated" style={{ display: "grid", gap: 12 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <strong>2. Leakage-Free Preprocessing &amp; Splits</strong>
                      <Sliders size={16} style={{ color: "var(--accent)" }} />
                    </div>

                    <div>
                      <span className="field-label">Features ({selectedFeatures.length} active)</span>
                      <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                        {allColumns
                          .filter((c) => c !== targetCol)
                          .map((col) => (
                            <label
                              key={col}
                              className="sub-surface"
                              style={{
                                display: "inline-flex",
                                alignItems: "center",
                                gap: 5,
                                padding: "4px 8px",
                                fontSize: 11.5,
                                cursor: "pointer",
                              }}
                            >
                              <input
                                type="checkbox"
                                checked={selectedFeatures.includes(col)}
                                onChange={() => handleToggleFeature(col)}
                              />
                              <span className="mono">{col}</span>
                            </label>
                          ))}
                      </div>
                    </div>

                    <div className="grid-3">
                      <div>
                        <label className="field-label" htmlFor="prep-num">Numeric Nulls</label>
                        <select id="prep-num" className="select" value={missingNumeric} onChange={(e) => setMissingNumeric(e.target.value)}>
                          <option value="median">Median</option>
                          <option value="mean">Mean</option>
                          <option value="constant_zero">Fill 0</option>
                          <option value="drop_rows">Drop Rows</option>
                        </select>
                      </div>
                      <div>
                        <label className="field-label" htmlFor="prep-cat">Cat Nulls</label>
                        <select id="prep-cat" className="select" value={missingCategorical} onChange={(e) => setMissingCategorical(e.target.value)}>
                          <option value="most_frequent">Most Frequent</option>
                          <option value="constant_missing">__MISSING__</option>
                          <option value="drop_rows">Drop Rows</option>
                        </select>
                      </div>
                      <div>
                        <label className="field-label" htmlFor="prep-scale">Scaling</label>
                        <select id="prep-scale" className="select" value={scalingStrategy} onChange={(e) => setScalingStrategy(e.target.value)}>
                          <option value="standard">StandardScaler</option>
                          <option value="minmax">MinMaxScaler</option>
                          <option value="robust">RobustScaler</option>
                          <option value="none">None</option>
                        </select>
                      </div>
                      <div>
                        <label className="field-label" htmlFor="prep-enc">Encoding</label>
                        <select id="prep-enc" className="select" value={encodingStrategy} onChange={(e) => setEncodingStrategy(e.target.value)}>
                          <option value="onehot">OneHot</option>
                          <option value="ordinal">Ordinal</option>
                        </select>
                      </div>
                      <div>
                        <label className="field-label" htmlFor="prep-out">Outliers</label>
                        <select id="prep-out" className="select" value={outlierStrategy} onChange={(e) => setOutlierStrategy(e.target.value)}>
                          <option value="none">Analyze Only</option>
                          <option value="clip_iqr">Clip IQR</option>
                        </select>
                      </div>
                      <div>
                        <label className="field-label" htmlFor="prep-dup">Duplicates</label>
                        <select id="prep-dup" className="select" value={String(removeDuplicates)} onChange={(e) => setRemoveDuplicates(e.target.value === "true")}>
                          <option value="true">Remove</option>
                          <option value="false">Keep</option>
                        </select>
                      </div>
                      <div>
                        <label className="field-label" htmlFor="prep-tr">Train Ratio</label>
                        <input id="prep-tr" className="input" type="number" step="0.05" min="0.4" max="0.9" value={trainRatio} onChange={(e) => setTrainRatio(e.target.value)} />
                      </div>
                      <div>
                        <label className="field-label" htmlFor="prep-val">Val Ratio</label>
                        <input id="prep-val" className="input" type="number" step="0.05" min="0.05" max="0.4" value={valRatio} onChange={(e) => setValRatio(e.target.value)} />
                      </div>
                      <div>
                        <label className="field-label" htmlFor="prep-te">Test Ratio</label>
                        <input id="prep-te" className="input" type="number" step="0.05" min="0.05" max="0.4" value={testRatio} onChange={(e) => setTestRatio(e.target.value)} />
                      </div>
                      <div>
                        <label className="field-label" htmlFor="prep-split-mode">Split Strategy</label>
                        <select id="prep-split-mode" className="select" value={splitStrategy} onChange={(e) => setSplitStrategy(e.target.value)}>
                          <option value="auto">Auto (Time-aware)</option>
                          <option value="stratified">Stratified</option>
                          <option value="random">Random</option>
                          <option value="time_based">Chronological (Time-based)</option>
                        </select>
                      </div>
                      <div>
                        <label className="field-label" htmlFor="prep-time-col">Time Column (optional)</label>
                        <select id="prep-time-col" className="select" value={timeColumn} onChange={(e) => setTimeColumn(e.target.value)}>
                          <option value="">Auto-detect</option>
                          {allColumns.filter((c) => c !== targetCol).map((c) => (
                            <option key={c} value={c}>{c}</option>
                          ))}
                        </select>
                      </div>
                    </div>

                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
                      <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 12.5 }}>
                        <input type="checkbox" checked={stratify} onChange={(e) => setStratify(e.target.checked)} />
                        <span>Stratified classification split</span>
                      </label>
                      <button type="submit" className="btn btn-primary" disabled={preprocessing}>
                        {preprocessing ? "Splitting..." : "Run Preprocessing & Save Splits"}
                      </button>
                    </div>
                  </form>
                </div>

                {prepSummary && (
                  <div className="panel-elevated" style={{ display: "grid", gap: 10 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
                      <div>
                        <strong>Preprocessing Summary</strong>
                        <div style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                          {prepSummary.leakage_prevention}
                        </div>
                      </div>
                      <Link to="/training" className="btn btn-primary btn-sm">
                        Continue to Model Training <ArrowRight size={13} />
                      </Link>
                    </div>
                    <div className="grid-kpi">
                      <MetricCard label="Rows Cleaned" value={`${prepSummary.rows_before} → ${prepSummary.rows_after}`} footnote={`Duplicates removed: ${prepSummary.duplicates_removed}`} />
                      <MetricCard label="Train Split" value={prepSummary.split_sizes?.train ?? 0} footnote="Fit scalers & encoders" tone="info" />
                      <MetricCard label="Validation Split" value={prepSummary.split_sizes?.validation ?? 0} footnote="Model selection" tone="accent" />
                      <MetricCard label="Test Split" value={prepSummary.split_sizes?.test ?? 0} footnote={`Strategy: ${prepSummary.split_strategy_used || (prepSummary.stratified ? "stratified" : "random")}${prepSummary.time_column_used ? ` (${prepSummary.time_column_used})` : ""}`} tone="success" />
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </>
      )}
    </PageStateGate>
  );
}
