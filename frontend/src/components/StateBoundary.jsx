import React from "react";
import { AlertTriangle, Inbox, Lock, RefreshCw } from "lucide-react";
import { useApp } from "../context/AppContext";

export function LoadingState({ title = "Loading module data..." }) {
  return (
    <div className="card" aria-busy="true" aria-label={title}>
      <div style={{ marginBottom: 14, fontWeight: 600, color: "var(--text-secondary)" }}>
        {title}
      </div>
      <div className="grid-kpi" style={{ marginBottom: 16 }}>
        <div className="skeleton-box" />
        <div className="skeleton-box" />
        <div className="skeleton-box" />
        <div className="skeleton-box" />
      </div>
      <div className="skeleton-box" style={{ height: 240 }} />
    </div>
  );
}

export function EmptyState({
  title = "No records available yet",
  description = "Upload a dataset, train a model, and deploy it to populate live ModelGuard AI metrics.",
  actionLabel,
  onAction,
}) {
  return (
    <div className="card state-panel">
      <div className="state-icon">
        <Inbox size={24} />
      </div>
      <h3 style={{ margin: 0, fontSize: 16 }}>{title}</h3>
      <p style={{ margin: 0, maxWidth: 460, color: "var(--text-muted)" }}>
        {description}
      </p>
      {onAction && actionLabel && (
        <button type="button" className="btn btn-primary" onClick={onAction}>
          {actionLabel}
        </button>
      )}
    </div>
  );
}

export function ErrorState({
  title = "Unable to load live telemetry",
  message = "The backend endpoint is not reachable or returned an error. Verify FastAPI and PostgreSQL connectivity.",
  onRetry,
  needsAuth = false,
  onSignIn,
}) {
  return (
    <div className="card state-panel" role="alert">
      <div
        className="state-icon"
        style={{
          background: needsAuth ? "var(--warning-soft)" : "var(--danger-soft)",
          color: needsAuth ? "var(--warning)" : "var(--danger)",
        }}
      >
        {needsAuth ? <Lock size={24} /> : <AlertTriangle size={24} />}
      </div>
      <h3 style={{ margin: 0, fontSize: 16 }}>{title}</h3>
      <p style={{ margin: 0, maxWidth: 520, color: "var(--text-muted)" }}>
        {message}
      </p>
      <div style={{ display: "flex", gap: 10, flexWrap: "wrap", justifyContent: "center" }}>
        {needsAuth && onSignIn && (
          <button type="button" className="btn btn-primary" onClick={onSignIn}>
            Sign In / Register
          </button>
        )}
        {onRetry && (
          <button type="button" className="btn" onClick={onRetry}>
            <RefreshCw size={15} /> Retry
          </button>
        )}
      </div>
    </div>
  );
}

export function PageStateGate({
  sectionName,
  emptyTitle,
  emptyDescription,
  liveLoading = false,
  liveError = null,
  onRetryLive,
  children,
}) {
  const { viewMode, setViewMode, checkBackendHealth, setAuthModalOpen } = useApp();

  if (viewMode === "loading" || (viewMode === "live" && liveLoading)) {
    return <LoadingState title={`Loading ${sectionName}...`} />;
  }

  if (viewMode === "empty") {
    return (
      <EmptyState
        title={emptyTitle || `No ${sectionName.toLowerCase()} records yet`}
        description={emptyDescription}
        actionLabel="Return to Live View"
        onAction={() => setViewMode("live")}
      />
    );
  }

  if (viewMode === "error") {
    return (
      <ErrorState
        title={`${sectionName} connection error`}
        onRetry={() => {
          setViewMode("live");
          checkBackendHealth();
        }}
      />
    );
  }

  if (viewMode === "live" && liveError) {
    const isAuthError = liveError.status === 401;
    return (
      <ErrorState
        title={
          isAuthError
            ? `Authentication required for ${sectionName}`
            : `Live ${sectionName} request failed`
        }
        message={liveError.message}
        needsAuth={isAuthError}
        onSignIn={() => setAuthModalOpen(true)}
        onRetry={onRetryLive || checkBackendHealth}
      />
    );
  }

  return <>{children}</>;
}
