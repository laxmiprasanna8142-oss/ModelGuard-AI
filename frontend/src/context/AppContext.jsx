import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { apiClient, extractApiError, getStoredToken, setStoredToken } from "../api/client";

const AppContext = createContext(null);

const STORAGE_THEME_KEY = "modelguard_enterprise_theme";

export const DEFAULT_WATCHDOG_SETTINGS = {
  enabled: true,
  intervalSeconds: 60,
  minIncomingRecords: 10,
  allowAutoRetrain: true,
  psiWarningThreshold: 0.1,
  psiCriticalThreshold: 0.25,
  driftShareThreshold: 0.3,
  performanceDropThreshold: 0.05,
  cooldownMinutes: 15,
  minImprovementDelta: 0.0,
};

export function AppProvider({ children }) {
  const [theme, setTheme] = useState(() => {
    const saved = localStorage.getItem(STORAGE_THEME_KEY);
    return saved === "dark" || saved === "light" ? saved : "light";
  });

  // Production mode uses live backend APIs; loading/empty/error allow inspecting states
  const [viewMode, setViewMode] = useState("live");

  const [backendHealth, setBackendHealth] = useState({
    status: "checking",
    databaseConnected: false,
    detail: "Checking /api/v1/health...",
    checkedAt: null,
  });

  const [currentUser, setCurrentUser] = useState(null);
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [liveUnreadAlerts, setLiveUnreadAlerts] = useState(0);
  const [notifications, setNotifications] = useState([]);
  const [toast, setToast] = useState(null);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem(STORAGE_THEME_KEY, theme);
  }, [theme]);

  const showToast = useCallback((message, tone = "info") => {
    setToast({ message, tone, id: Date.now() });
  }, []);

  useEffect(() => {
    if (!toast) return undefined;
    const timer = setTimeout(() => setToast(null), 4000);
    return () => clearTimeout(timer);
  }, [toast]);

  const toggleTheme = useCallback(() => {
    setTheme((prev) => (prev === "dark" ? "light" : "dark"));
  }, []);

  const loadCurrentUser = useCallback(async () => {
    if (!getStoredToken()) {
      setCurrentUser(null);
      return;
    }
    try {
      const resp = await apiClient.get("/auth/me");
      setCurrentUser(resp.data);
    } catch {
      setStoredToken(null);
      setCurrentUser(null);
    }
  }, []);

  const checkBackendHealth = useCallback(async () => {
    setBackendHealth((prev) => ({ ...prev, status: "checking" }));
    try {
      const response = await apiClient.get("/health", { timeout: 2500 });
      const data = response.data;
      const dbConnected = Boolean(data.database?.connected);
      setBackendHealth({
        status: data.status || "ok",
        databaseConnected: dbConnected,
        detail: dbConnected
          ? "Backend API and PostgreSQL connected"
          : `Backend API reachable (PostgreSQL: ${data.database?.detail || "not connected"})`,
        checkedAt: new Date().toLocaleTimeString(),
      });
    } catch {
      setBackendHealth({
        status: "offline",
        databaseConnected: false,
        detail: "FastAPI backend unreachable at /api/v1/health",
        checkedAt: new Date().toLocaleTimeString(),
      });
    }
  }, []);

  const refreshNotifications = useCallback(async () => {
    if (!getStoredToken()) {
      setNotifications([]);
      setLiveUnreadAlerts(0);
      return;
    }
    try {
      const resp = await apiClient.get("/alerts?limit=20");
      const items = resp.data || [];
      setNotifications(items.filter((a) => !a.acknowledged || a.resolution_status === "OPEN"));
      setLiveUnreadAlerts(items.filter((a) => a.resolution_status === "OPEN").length);
    } catch {
      // Ignore transient poll errors
    }
  }, []);

  const acknowledgeNotification = useCallback(
    async (alertId) => {
      await apiClient.post(`/alerts/${alertId}/acknowledge`);
      await refreshNotifications();
    },
    [refreshNotifications]
  );

  useEffect(() => {
    checkBackendHealth();
    loadCurrentUser();
    refreshNotifications();
    const timer = setInterval(refreshNotifications, 25000);
    return () => clearInterval(timer);
  }, [checkBackendHealth, loadCurrentUser, refreshNotifications]);

  const loginUser = useCallback(
    async (email, password) => {
      const resp = await apiClient.post("/auth/login", { email, password });
      setStoredToken(resp.data.access_token);
      setCurrentUser(resp.data.user);
      setAuthModalOpen(false);
      showToast(`Signed in as ${resp.data.user.email}`, "success");
      refreshNotifications();
      return resp.data.user;
    },
    [showToast, refreshNotifications]
  );

  const registerUser = useCallback(
    async (email, fullName, password, role = "ml_engineer") => {
      const resp = await apiClient.post("/auth/register", {
        email,
        full_name: fullName,
        password,
        role,
      });
      setStoredToken(resp.data.access_token);
      setCurrentUser(resp.data.user);
      setAuthModalOpen(false);
      showToast(`Account created for ${resp.data.user.email} (${resp.data.user.role})`, "success");
      refreshNotifications();
      return resp.data.user;
    },
    [showToast, refreshNotifications]
  );

  const logoutUser = useCallback(() => {
    setStoredToken(null);
    setCurrentUser(null);
    setLiveUnreadAlerts(0);
    setNotifications([]);
    showToast("Signed out.", "info");
  }, [showToast]);

  return (
    <AppContext.Provider
      value={{
        theme,
        toggleTheme,
        setTheme,
        viewMode,
        setViewMode,
        backendHealth,
        checkBackendHealth,
        currentUser,
        authModalOpen,
        setAuthModalOpen,
        loginUser,
        registerUser,
        logoutUser,
        liveUnreadAlerts,
        setLiveUnreadAlerts,
        unreadAlertsCount: liveUnreadAlerts,
        notifications,
        refreshNotifications,
        acknowledgeNotification,
        toast,
        setToast,
        showToast,
        extractApiError,
      }}
    >
      {children}
    </AppContext.Provider>
  );
}

export function useApp() {
  const ctx = useContext(AppContext);
  if (!ctx) {
    throw new Error("useApp must be used inside AppProvider");
  }
  return ctx;
}
