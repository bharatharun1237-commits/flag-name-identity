import React, { useCallback, useEffect, useState } from 'react';
import Footer from './components/Footer';
import Navbar from './components/Navbar';
import HomePage from './pages/HomePage';
import InstructionsPage from './pages/InstructionsPage';
import { checkBackendHealth } from './services/api';

function resolvePageFromPath(pathname) {
  const normalized = pathname.toLowerCase().replace(/\/+$/, '') || '/';
  if (normalized === '/instructions' || normalized === '/how-to-use') {
    return 'instructions';
  }
  return 'home';
}

export default function App() {
  const [currentPage, setCurrentPage] = useState(() =>
    resolvePageFromPath(window.location.pathname)
  );
  const [health, setHealth] = useState({ connection: 'checking' });

  const navigate = useCallback((targetPage) => {
    const targetPath = targetPage === 'instructions' ? '/instructions' : '/';
    if (window.location.pathname !== targetPath) {
      window.history.pushState({ page: targetPage }, '', targetPath);
    }
    setCurrentPage(targetPage);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }, []);

  useEffect(() => {
    const handlePopState = () => {
      setCurrentPage(resolvePageFromPath(window.location.pathname));
    };
    window.addEventListener('popstate', handlePopState);
    return () => window.removeEventListener('popstate', handlePopState);
  }, []);

  useEffect(() => {
    let active = true;
    let pollTimer = null;

    const refreshHealth = async () => {
      try {
        const data = await checkBackendHealth();
        if (!active) return;
        setHealth({ connection: 'online', ...data });

        // Poll gently while CLIP finishes warming up on first server boot.
        if (!data.model_ready && data.model_status !== 'error') {
          pollTimer = window.setTimeout(refreshHealth, 4000);
        }
      } catch {
        if (!active) return;
        setHealth({ connection: 'offline', model_ready: false });
        pollTimer = window.setTimeout(refreshHealth, 12000);
      }
    };

    refreshHealth();

    return () => {
      active = false;
      if (pollTimer) {
        window.clearTimeout(pollTimer);
      }
    };
  }, []);

  return (
    <div className="app-shell">
      <Navbar currentPage={currentPage} onNavigate={navigate} health={health} />

      {currentPage === 'instructions' ? (
        <InstructionsPage onBackHome={() => navigate('home')} />
      ) : (
        <HomePage onNavigate={navigate} />
      )}

      <Footer onNavigate={navigate} />
    </div>
  );
}
