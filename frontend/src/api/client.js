import axios from "axios";

const TOKEN_STORAGE_KEY = "modelguard_access_token";

export const apiClient = axios.create({
  baseURL: "/api/v1",
  timeout: 30000,
});

apiClient.interceptors.request.use((config) => {
  const token = localStorage.getItem(TOKEN_STORAGE_KEY);
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

export function getStoredToken() {
  return localStorage.getItem(TOKEN_STORAGE_KEY);
}

export function setStoredToken(token) {
  if (token) {
    localStorage.setItem(TOKEN_STORAGE_KEY, token);
  } else {
    localStorage.removeItem(TOKEN_STORAGE_KEY);
  }
}

export function extractApiError(err, fallback = "Request failed") {
  return (
    err?.response?.data?.detail ||
    err?.message ||
    fallback
  );
}
