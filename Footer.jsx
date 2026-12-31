import React from 'react';

export default function Footer({ onNavigate }) {
  return (
    <footer className="footer">
      <div className="container footer__inner">
        <div className="footer__brand">
          <strong>FLAG IDENTIFYING</strong>
          <p className="footer__note">
            AI-Powered Country Flag Recognition System powered by{' '}
            <code>openai/clip-vit-base-patch32</code> across 195 sovereign country profiles.
            Confidence scores are AI similarity estimates, not guarantees of accuracy.
          </p>
        </div>

        <div className="footer__links">
          <button type="button" className="footer__link" onClick={() => onNavigate('home')}>
            Identify Flag
          </button>
          <button
            type="button"
            className="footer__link"
            onClick={() => onNavigate('instructions')}
          >
            How to Use
          </button>
        </div>
      </div>
    </footer>
  );
}
