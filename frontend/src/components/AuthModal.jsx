import React, { useState } from "react";
import { X } from "lucide-react";
import { extractApiError } from "../api/client";
import { useApp } from "../context/AppContext";

export default function AuthModal() {
  const { authModalOpen, setAuthModalOpen, loginUser, registerUser } = useApp();
  const [mode, setMode] = useState("login");
  const [email, setEmail] = useState("");
  const [fullName, setFullName] = useState("");
  const [password, setPassword] = useState("");
  const [role, setRole] = useState("ml_engineer");
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  if (!authModalOpen) return null;

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setSubmitting(true);
    try {
      if (mode === "login") {
        await loginUser(email, password);
      } else {
        await registerUser(email, fullName, password, role);
      }
    } catch (err) {
      setError(extractApiError(err, "Authentication failed."));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 70,
        background: "rgba(2, 6, 23, 0.65)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: 16,
      }}
    >
      <div className="card" style={{ width: "100%", maxWidth: 420 }}>
        <div className="card-header">
          <div>
            <h2 className="card-title">
              {mode === "login" ? "Sign In to ModelGuard AI" : "Create ModelGuard Account"}
            </h2>
            <p className="card-subtitle">
              JWT authentication against FastAPI /api/v1/auth
            </p>
          </div>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setAuthModalOpen(false)}
            aria-label="Close sign in dialog"
          >
            <X size={14} />
          </button>
        </div>

        <form onSubmit={handleSubmit} style={{ display: "grid", gap: 12 }}>
          {mode === "register" && (
            <>
              <div>
                <label className="field-label" htmlFor="auth-name">
                  Full Name
                </label>
                <input
                  id="auth-name"
                  className="input"
                  required
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  placeholder="Jane Doe"
                />
              </div>
              <div>
                <label className="field-label" htmlFor="auth-role">
                  Platform Role (RBAC)
                </label>
                <select
                  id="auth-role"
                  className="select"
                  value={role}
                  onChange={(e) => setRole(e.target.value)}
                >
                  <option value="ml_engineer">ML Engineer (Full Train &amp; Deploy)</option>
                  <option value="operator">Operator (Watchdog &amp; Retraining)</option>
                  <option value="viewer">Viewer (Read-Only Auditing)</option>
                </select>
              </div>
            </>
          )}

          <div>
            <label className="field-label" htmlFor="auth-email">
              Email
            </label>
            <input
              id="auth-email"
              className="input"
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="engineer@company.com"
            />
          </div>

          <div>
            <label className="field-label" htmlFor="auth-password">
              Password
            </label>
            <input
              id="auth-password"
              className="input"
              type="password"
              required
              minLength={6}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Minimum 6 characters"
            />
          </div>

          {error && (
            <div className="banner banner-danger" role="alert" style={{ flexDirection: "column", alignItems: "flex-start", gap: 6 }}>
              <span>{error}</span>
              {mode === "register" && error.toLowerCase().includes("already exists") && (
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    setError("");
                    setMode("login");
                  }}
                >
                  Switch to Sign In with {email}
                </button>
              )}
            </div>
          )}

          <button type="submit" className="btn btn-primary" disabled={submitting}>
            {submitting
              ? "Please wait..."
              : mode === "login"
                ? "Sign In"
                : "Register & Sign In"}
          </button>

          <button
            type="button"
            className="btn"
            onClick={() => {
              setError("");
              setMode(mode === "login" ? "register" : "login");
            }}
          >
            {mode === "login"
              ? "Need an account? Register"
              : "Already have an account? Sign In"}
          </button>
        </form>
      </div>
    </div>
  );
}
