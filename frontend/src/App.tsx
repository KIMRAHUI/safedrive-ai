import React, { Suspense } from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { AuthProvider, useAuth } from './context/AuthContext';
import { UploadProvider } from './context/UploadContext';
import { LandingPage } from './pages/LandingPage';
import { LoginPage } from './pages/LoginPage';
import { NicknamePage } from './pages/NicknamePage';
import { UploadPage } from './pages/UploadPage';
import { AnalysisPage } from './pages/AnalysisPage';
import { HistoryPage } from './pages/HistoryPage';
import { PageLoading } from './components/common/PageLoading';
import { ScrollToTop } from './components/common/ScrollToTop';

// Lazy load preview routes only in DEV mode
const WebLandingPreview = import.meta.env.DEV
  ? React.lazy(() => import('./pages/preview/Web-Landing.preview'))
  : () => null;

const WebLoginPreview = import.meta.env.DEV
  ? React.lazy(() => import('./pages/preview/Web-Login.preview'))
  : () => null;

const WebNicknamePreview = import.meta.env.DEV
  ? React.lazy(() => import('./pages/preview/Web-Nickname.preview'))
  : () => null;

const WebUploadPreview = import.meta.env.DEV
  ? React.lazy(() => import('./pages/preview/Web-Upload.preview'))
  : () => null;

const WebIntakePreview = import.meta.env.DEV
  ? React.lazy(() => import('./pages/preview/Web-Intake.preview'))
  : () => null;

const WebScenesPreview = import.meta.env.DEV
  ? React.lazy(() => import('./pages/preview/Web-Scenes.preview'))
  : () => null;

const WebReviewPreview = import.meta.env.DEV
  ? React.lazy(() => import('./pages/preview/Web-Review.preview'))
  : () => null;

const WebDonePreview = import.meta.env.DEV
  ? React.lazy(() => import('./pages/preview/Web-Done.preview'))
  : () => null;

const WebHistoryPreview = import.meta.env.DEV
  ? React.lazy(() => import('./pages/preview/Web-History.preview'))
  : () => null;

const ComponentsPreview = import.meta.env.DEV
  ? React.lazy(() => import('./pages/preview/Components.preview'))
  : () => null;

const HomeRoute: React.FC = () => {
  const { user, isLoading } = useAuth();

  if (isLoading) {
    return (
      <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
        <PageLoading />
      </div>
    );
  }

  if (user && (user.nickname === null || user.nickname === '')) {
    return <Navigate to="/onboarding/nickname" replace />;
  }

  return <LandingPage />;
};

const RootRoute: React.FC = () => {
  const { user, isLoading } = useAuth();

  if (isLoading) {
    return (
      <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
        <PageLoading />
      </div>
    );
  }

  if (!user) {
    return <LandingPage />;
  }

  if (user.nickname === null || user.nickname === '') {
    return <Navigate to="/onboarding/nickname" replace />;
  }

  return <UploadPage />;
};

const LoginRoute: React.FC = () => {
  const { user, isLoading } = useAuth();

  if (isLoading) {
    return (
      <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
        <PageLoading />
      </div>
    );
  }

  if (user) {
    if (user.nickname === null || user.nickname === '') {
      return <Navigate to="/onboarding/nickname" replace />;
    }
    return <Navigate to="/" replace />;
  }

  return <LoginPage />;
};

const NicknameRoute: React.FC = () => {
  const { user, isLoading } = useAuth();

  if (isLoading) {
    return (
      <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
        <PageLoading />
      </div>
    );
  }

  if (!user) {
    return <Navigate to="/login" replace />;
  }

  if (user.nickname) {
    return <Navigate to="/" replace />;
  }

  return <NicknamePage />;
};

const AnalysisRoute: React.FC = () => {
  const { user, isLoading } = useAuth();

  if (isLoading) {
    return (
      <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
        <PageLoading />
      </div>
    );
  }

  if (!user) {
    return <Navigate to="/login" replace />;
  }

  if (user.nickname === null || user.nickname === '') {
    return <Navigate to="/onboarding/nickname" replace />;
  }

  return <AnalysisPage />;
};

const HistoryRoute: React.FC = () => {
  const { user, isLoading } = useAuth();

  if (isLoading) {
    return (
      <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
        <PageLoading />
      </div>
    );
  }

  if (!user) {
    return <Navigate to="/login" replace />;
  }

  if (user.nickname === null || user.nickname === '') {
    return <Navigate to="/onboarding/nickname" replace />;
  }

  return <HistoryPage />;
};

export const AppRoutes: React.FC = () => {
  return (
    <Suspense
      fallback={
        <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
          <PageLoading />
        </div>
      }
    >
      <Routes>
        <Route path="/home" element={<HomeRoute />} />
        <Route path="/" element={<RootRoute />} />
        <Route path="/login" element={<LoginRoute />} />
        <Route path="/onboarding/nickname" element={<NicknameRoute />} />
        <Route path="/analyses/new" element={<AnalysisRoute />} />
        <Route path="/analyses/:id" element={<AnalysisRoute />} />
        <Route path="/reports" element={<HistoryRoute />} />

        {/* Development preview routes */}
        {import.meta.env.DEV && (
          <>
            <Route path="/__preview/Web-Landing" element={<WebLandingPreview />} />
            <Route path="/__preview/Web-Login" element={<WebLoginPreview />} />
            <Route path="/__preview/Web-Nickname" element={<WebNicknamePreview />} />
            <Route path="/__preview/Web-Upload" element={<WebUploadPreview />} />
            <Route path="/__preview/Web-Intake" element={<WebIntakePreview />} />
            <Route path="/__preview/Web-Scenes" element={<WebScenesPreview />} />
            <Route path="/__preview/Web-Review" element={<WebReviewPreview />} />
            <Route path="/__preview/Web-Done" element={<WebDonePreview />} />
            <Route path="/__preview/Web-History" element={<WebHistoryPreview />} />
            <Route path="/__preview/components" element={<ComponentsPreview />} />
          </>
        )}

        {/* Fallback */}
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Suspense>
  );
};

export const App: React.FC = () => {
  return (
    <BrowserRouter>
      <ScrollToTop />
      <AuthProvider>
        <UploadProvider>
          <AppRoutes />
        </UploadProvider>
      </AuthProvider>
    </BrowserRouter>
  );
};

export default App;
