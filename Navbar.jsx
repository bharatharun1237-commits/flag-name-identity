import React from 'react';

export default function Navbar({ currentPage, onNavigate, health }) {
  const getStatusMeta = () => {
    if (!health || health.connection === 'checking') {
      return {
        dotClass: 'status-dot status-dot--loading',
        label: 'Checking AI Server...',
      };
    }
    if (health.connection === 'offline' || health.model_status === 'error') {
      return {
        dotClass: 'status-dot status-dot--offline',
        label: 'AI Backend Offline',
      };
    }
    if (health.model_ready) {
      return {
        dotClass: 'status-dot status-dot--ready',
        label: `AI Ready (${health.countries_supported || 195} Flags)`,
      };
    }
    return {
      dotClass: 'status-dot status-dot--loading',
      label: 'Warming Up CLIP Model...',
    };
  };

  const statusMeta = getStatusMeta();

  return (
    <header className="navbar">
      <div className="container navbar__inner">
        <button
          type="button"
          className="brand"
          onClick={() => onNavigate('home')}
          aria-label="Go to FLAG IDENTIFYING home page"
        >
          <span className="brand__icon" aria-hidden="true">
            <svg viewBox="0 0 36 36" fill="none">
              <rect width="36" height="36" rx="10" fill="url(#navGrad)" />
              <rect x="9.5" y="7.5" width="2.4" height="21" rx="1.2" fill="#FFFFFF" />
              <path
                d="M12 9.2C15.8 7.8 19.2 10.6 22.8 9.4C24.8 8.8 26.4 8.6 27.5 9.2V19.6C26 19 24.4 19.2 22.4 19.9C18.8 21.1 15.6 18.5 12 19.9V9.2Z"
                fill="#38BDF8"
              />
              <defs>
                <linearGradient id="navGrad" x1="0" y1="0" x2="36" y2="36" gradientUnits="userSpaceOnUse">
                  <stop stopColor="#0F294A" />
                  <stop offset="1" stopColor="#1D4ED8" />
                </linearGradient>
              </defs>
            </svg>
          </span>
          <span className="brand__text">
            <span className="brand__name">FLAG IDENTIFYING</span>
            <span className="brand__tag">CLIP Vision AI</span>
          </span>
        </button>

        <nav className="nav-links" aria-label="Primary Navigation">
          <button
            type="button"
            className={`nav-link ${currentPage === 'home' ? 'nav-link--active' : ''}`}
            onClick={() => onNavigate('home')}
          >
            Flag Identification
          </button>
          <button
            type="button"
            className={`nav-link ${currentPage === 'instructions' ? 'nav-link--active' : ''}`}
            onClick={() => onNavigate('instructions')}
          >
            How to Use
          </button>
        </nav>

        <div className="status-pill" title="Live backend model readiness">
          <span className={statusMeta.dotClass} aria-hidden="true" />
          <span>{statusMeta.label}</span>
        </div>
      </div>
    </header>
  );
}
