import React, { useState } from "react";
import { Link, NavLink, useLocation } from "react-router-dom";
import {
  Activity,
  BarChart3,
  Bell,
  Bot,
  Boxes,
  Check,
  ChevronLeft,
  ChevronRight,
  Command,
  Cpu,
  Database,
  FileBarChart2,
  FilePlus2,
  FlaskConical,
  History,
  LogIn,
  LogOut,
  Menu,
  Moon,
  RefreshCw,
  Rocket,
  Settings,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Sun,
  X,
} from "lucide-react";
import { useApp } from "../context/AppContext";
import AuthModal from "./AuthModal";

export const NAV_GROUPS = [
  {
    label: "Overview",
    items: [
      { to: "/", label: "Command Center", icon: Command },
    ],
  },
  {
    label: "ML Lifecycle",
    items: [
      { to: "/datasets", label: "Datasets", icon: Database },
      { to: "/training", label: "Model Training Studio", icon: Cpu },
      { to: "/import-model", label: "Import Existing Model", icon: FilePlus2 },
      { to: "/registry", label: "Model Registry", icon: Boxes },
      { to: "/deployments", label: "Deployment Center", icon: Rocket },
      { to: "/predictions", label: "Prediction Monitor", icon: Sparkles },
    ],
  },
  {
    label: "Intelligence",
    items: [
      { to: "/drift", label: "Drift Intelligence", icon: Activity },
      { to: "/performance", label: "Performance Analytics", icon: BarChart3 },
      { to: "/evolution", label: "Model Evolution Lab", icon: FlaskConical },
    ],
  },
  {
    label: "Autonomous Operations",
    items: [
      { to: "/watchdog", label: "Cloud Watchdog", icon: Bot },
      { to: "/alerts", label: "Incident Center", icon: ShieldAlert, showCount: true },
      { to: "/retraining", label: "Retraining Center", icon: History },
    ],
  },
  {
    label: "Management",
    items: [
      { to: "/reports", label: "Reports", icon: FileBarChart2 },
      { to: "/settings", label: "Settings", icon: Settings },
    ],
  },
];

const ALL_ITEMS = NAV_GROUPS.flatMap((group) =>
  group.items.map((item) => ({ ...item, groupLabel: group.label }))
);

const COLLAPSE_KEY = "modelguard_sidebar_collapsed";

export default function Layout({ children }) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const [notifOpen, setNotifOpen] = useState(false);
  const [collapsed, setCollapsed] = useState(
    () => localStorage.getItem(COLLAPSE_KEY) === "true"
  );
  const location = useLocation();
  const {
    theme,
    toggleTheme,
    backendHealth,
    checkBackendHealth,
    currentUser,
    setAuthModalOpen,
    logoutUser,
    unreadAlertsCount,
    notifications,
    acknowledgeNotification,
    toast,
    setToast,
  } = useApp();

  const toggleCollapsed = () => {
    setCollapsed((prev) => {
      const next = !prev;
      localStorage.setItem(COLLAPSE_KEY, String(next));
      return next;
    });
  };

  const currentNav =
    ALL_ITEMS.find((item) => item.to === location.pathname) || ALL_ITEMS[0];

  const healthBadgeClass =
    backendHealth.status === "ok"
      ? "badge-success"
      : backendHealth.status === "degraded"
        ? "badge-warning"
        : "badge-danger";

  const healthLabel =
    backendHealth.status === "ok"
      ? "Engine Online"
      : backendHealth.status === "degraded"
        ? "API Online · DB Degraded"
        : backendHealth.status === "checking"
          ? "Checking..."
          : "API Offline";

  return (
    <div className="app-shell">
      <AuthModal />
      <div
        className={`sidebar-backdrop ${mobileOpen ? "open" : ""}`}
        onClick={() => setMobileOpen(false)}
      />

      <aside
        className={`sidebar ${collapsed ? "collapsed" : ""} ${mobileOpen ? "open" : ""}`}
        aria-label="Main navigation"
      >
        <div className="sidebar-brand">
          <div className="brand-mark" title="ModelGuard AI">
            <span className="brand-icon">
              <ShieldCheck size={18} />
            </span>
            {!collapsed && (
              <div style={{ minWidth: 0 }}>
                ModelGuard AI
                <span className="brand-sub">Autonomous MLOps</span>
              </div>
            )}
          </div>

          <button
            type="button"
            className="sidebar-collapse-btn desktop-only"
            onClick={toggleCollapsed}
            title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          >
            {collapsed ? <ChevronRight size={14} /> : <ChevronLeft size={14} />}
          </button>

          <button
            type="button"
            className="sidebar-collapse-btn mobile-only"
            onClick={() => setMobileOpen(false)}
            aria-label="Close navigation menu"
          >
            <X size={15} />
          </button>
        </div>

        <nav className="sidebar-nav">
          {NAV_GROUPS.map((group) => (
            <div key={group.label}>
              <div className="nav-group-label">{group.label}</div>
              <div className="nav-list">
                {group.items.map((item) => {
                  const Icon = item.icon;
                  return (
                    <NavLink
                      key={item.to}
                      to={item.to}
                      end={item.to === "/"}
                      title={collapsed ? item.label : undefined}
                      className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}
                      onClick={() => setMobileOpen(false)}
                    >
                      <span className="nav-link-left">
                        <Icon size={16} style={{ flexShrink: 0 }} />
                        {!collapsed && <span>{item.label}</span>}
                      </span>
                      {item.showCount && unreadAlertsCount > 0 && (
                        <span className="nav-count" title={`${unreadAlertsCount} open incident(s)`}>
                          {unreadAlertsCount}
                        </span>
                      )}
                    </NavLink>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>

        <div className="sidebar-footer">
          {collapsed ? (
            <span
              className="status-dot"
              style={{
                background:
                  backendHealth.status === "ok"
                    ? "var(--success)"
                    : backendHealth.status === "degraded"
                      ? "var(--warning)"
                      : "var(--danger)",
              }}
              title={healthLabel}
            />
          ) : (
            <>
              <div style={{ fontWeight: 600, color: "#cbd5e1", marginBottom: 2 }}>
                Watchdog Control Plane
              </div>
              <div>FastAPI · Scikit-learn · Evidently</div>
            </>
          )}
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="btn btn-sm mobile-only"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation menu"
            >
              <Menu size={16} />
            </button>
            <div className="topbar-breadcrumb">
              <span className="topbar-group">{currentNav.groupLabel}</span>
              <span className="topbar-sep">/</span>
              <h1 className="topbar-title">{currentNav.label}</h1>
            </div>
          </div>

          <div className="topbar-actions">
            <span
              className={`badge ${healthBadgeClass}`}
              title={backendHealth.detail}
            >
              <span
                className="status-dot"
                style={{ background: "currentColor" }}
              />
              <span>{healthLabel}</span>
            </span>

            <button
              type="button"
              className="btn btn-sm"
              onClick={checkBackendHealth}
              title="Refresh API & database connectivity check"
              aria-label="Refresh health status"
            >
              <RefreshCw size={13} />
            </button>

            <div className="notif-wrapper">
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setNotifOpen((prev) => !prev)}
                aria-label="Monitoring notifications"
                title="In-app monitoring notifications"
              >
                <Bell size={13} />
                {unreadAlertsCount > 0 && (
                  <span className="badge badge-danger" style={{ padding: "1px 5px", fontSize: 10 }}>
                    {unreadAlertsCount}
                  </span>
                )}
              </button>
              {notifOpen && (
                <div className="notif-popover" role="dialog" aria-label="Monitoring notifications">
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <strong style={{ fontSize: 12.5 }}>Monitoring Notifications</strong>
                    <Link
                      to="/alerts"
                      className="btn btn-sm"
                      onClick={() => setNotifOpen(false)}
                    >
                      Incident Center
                    </Link>
                  </div>
                  {(notifications || []).length === 0 ? (
                    <div style={{ fontSize: 12, color: "var(--text-muted)", padding: "8px 0" }}>
                      No unacknowledged monitoring notifications.
                    </div>
                  ) : (
                    <div style={{ display: "flex", flexDirection: "column", gap: 6, maxHeight: 280, overflowY: "auto" }}>
                      {notifications.slice(0, 6).map((n) => (
                        <div key={n.id} className="panel-elevated" style={{ padding: "8px 10px" }}>
                          <div style={{ display: "flex", justifyContent: "space-between", gap: 6, marginBottom: 3 }}>
                            <span className={`badge ${n.severity === "CRITICAL" ? "badge-danger" : n.severity === "WARNING" ? "badge-warning" : "badge-info"}`}>
                              {n.severity}
                            </span>
                            {!n.acknowledged && (
                              <button
                                type="button"
                                className="btn btn-sm"
                                style={{ padding: "2px 6px", fontSize: 10.5 }}
                                onClick={() => acknowledgeNotification(n.id)}
                              >
                                <Check size={10} /> Ack
                              </button>
                            )}
                          </div>
                          <div style={{ fontWeight: 600, fontSize: 12 }}>{n.title}</div>
                          <div className="mono" style={{ fontSize: 10.5, color: "var(--text-muted)" }}>
                            {n.alert_type} · {new Date(n.created_at).toLocaleTimeString()}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>

            {currentUser ? (
              <button
                type="button"
                className="btn btn-sm"
                onClick={logoutUser}
                title={`Signed in as ${currentUser.email} (${currentUser.role}) — click to sign out`}
              >
                <LogOut size={13} />
                <span>{currentUser.full_name}</span>
                <span className="badge badge-neutral" style={{ padding: "1px 5px", fontSize: 10 }}>
                  {currentUser.role}
                </span>
              </button>
            ) : (
              <button
                type="button"
                className="btn btn-sm btn-primary"
                onClick={() => setAuthModalOpen(true)}
              >
                <LogIn size={13} />
                <span>Sign In</span>
              </button>
            )}

            <button
              type="button"
              className="btn btn-sm"
              onClick={toggleTheme}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
              title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
            >
              {theme === "dark" ? <Sun size={14} /> : <Moon size={14} />}
            </button>
          </div>
        </header>

        <main className="page-content" key={location.pathname}>
          {children}
        </main>
      </div>

      {toast && (
        <div className="toast-bar" role="status">
          <span
            className="status-dot"
            style={{
              background:
                toast.tone === "success"
                  ? "var(--success)"
                  : toast.tone === "warning"
                    ? "var(--warning)"
                    : "var(--accent)",
            }}
          />
          <span style={{ fontSize: 12.5, flex: 1 }}>{toast.message}</span>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setToast(null)}
            aria-label="Dismiss notification"
          >
            <X size={13} />
          </button>
        </div>
      )}
    </div>
  );
}
