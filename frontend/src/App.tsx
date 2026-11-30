import React from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { SubjectProvider } from './hooks/useSubject';
import { DashboardLayout } from './layouts/DashboardLayout';
import { DashboardPage } from './pages/DashboardPage';
import { FusionPage } from './pages/FusionPage';
import { GaitPage } from './pages/GaitPage';
import { HandwritingPage } from './pages/HandwritingPage';
import { HistoryPage } from './pages/HistoryPage';
import { LandingPage } from './pages/LandingPage';
import { ModelLifecyclePage } from './pages/ModelLifecyclePage';
import { ResearchPage } from './pages/ResearchPage';
import { SettingsPage } from './pages/SettingsPage';
import { VoicePage } from './pages/VoicePage';

export const App: React.FC = () => {
  return (
    <SubjectProvider>
      <BrowserRouter>
        <Routes>
          <Route element={<DashboardLayout />}>
            <Route path="/" element={<LandingPage />} />
            <Route path="/dashboard" element={<DashboardPage />} />
            <Route path="/voice" element={<VoicePage />} />
            <Route path="/handwriting" element={<HandwritingPage />} />
            <Route path="/gait" element={<GaitPage />} />
            <Route path="/fusion" element={<FusionPage />} />
            <Route path="/history" element={<HistoryPage />} />
            <Route path="/research" element={<ResearchPage />} />
            <Route path="/models" element={<ModelLifecyclePage />} />
            <Route path="/settings" element={<SettingsPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </SubjectProvider>
  );
};

export default App;
