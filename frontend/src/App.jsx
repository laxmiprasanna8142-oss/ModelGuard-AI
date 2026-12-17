import React from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import { AppProvider } from "./context/AppContext";
import AlertsPage from "./pages/AlertsPage";
import DatasetsPage from "./pages/DatasetsPage";
import DeploymentsPage from "./pages/DeploymentsPage";
import DriftMonitoringPage from "./pages/DriftMonitoringPage";
import ImportModelPage from "./pages/ImportModelPage";
import ModelEvolutionLabPage from "./pages/ModelEvolutionLabPage";
import OverviewPage from "./pages/OverviewPage";
import PerformanceMonitoringPage from "./pages/PerformanceMonitoringPage";
import PredictionsPage from "./pages/PredictionsPage";
import RegistryPage from "./pages/RegistryPage";
import ReportsPage from "./pages/ReportsPage";
import RetrainingHistoryPage from "./pages/RetrainingHistoryPage";
import SettingsPage from "./pages/SettingsPage";
import TrainingPage from "./pages/TrainingPage";
import WatchdogPage from "./pages/WatchdogPage";

export default function App() {
  return (
    <AppProvider>
      <BrowserRouter>
        <Layout>
          <Routes>
            <Route path="/" element={<OverviewPage />} />
            <Route path="/datasets" element={<DatasetsPage />} />
            <Route path="/training" element={<TrainingPage />} />
            <Route path="/import-model" element={<ImportModelPage />} />
            <Route path="/registry" element={<RegistryPage />} />
            <Route path="/deployments" element={<DeploymentsPage />} />
            <Route path="/predictions" element={<PredictionsPage />} />
            <Route path="/drift" element={<DriftMonitoringPage />} />
            <Route path="/performance" element={<PerformanceMonitoringPage />} />
            <Route path="/evolution" element={<ModelEvolutionLabPage />} />
            <Route path="/watchdog" element={<WatchdogPage />} />
            <Route path="/retraining" element={<RetrainingHistoryPage />} />
            <Route path="/alerts" element={<AlertsPage />} />
            <Route path="/reports" element={<ReportsPage />} />
            <Route path="/settings" element={<SettingsPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Layout>
      </BrowserRouter>
    </AppProvider>
  );
}
