import React from 'react';

export default function ResultCard({
  result,
  previewUrl,
  confirmationState,
  onConfirmYes,
  onConfirmNo,
  onResetAll,
}) {
  if (!result) return null;

  const isNotFlag = result.status === 'not_a_flag' || !result.is_flag;
  const isLowConfidence = result.status === 'low_confidence';
  const details = result.country_details;
  const diagnostics = result.visual_diagnostics;
  const candidates = result.top_candidates || [];

  const getConfidenceTierClass = (pct) => {
    if (pct >= 75) return 'confidence-pill--high';
    if (pct >= 52) return 'confidence-pill--medium';
    return 'confidence-pill--low';
  };

  return (
    <section
      className="card result-card animate-fade-up"
      aria-label="Flag Identification Results"
      aria-live="polite"
    >
      <div className="card__header result-card__header">
        <div>
          <span className="section-kicker">Step 2 — AI Identification Output</span>
          <h2 className="card__title">
            {isNotFlag ? 'Image Review Notice' : 'Identification Result'}
          </h2>
        </div>

        {!isNotFlag && (
          <div className={`confidence-pill ${getConfidenceTierClass(result.confidence_percent)}`}>
            <span className="confidence-pill__label">Confidence</span>
            <span className="confidence-pill__value">{Math.round(result.confidence_percent)}%</span>
          </div>
        )}
      </div>

      <div className="result-grid">
        {previewUrl && (
          <div className="result-thumb-box">
            <img src={previewUrl} alt="Analyzed flag submission" className="result-thumb-box__img" />
            {diagnostics && (
              <div className="result-thumb-box__meta">
                <span>{diagnostics.format}</span>
                <span>
                  {diagnostics.width}×{diagnostics.height}
                </span>
                <span>{diagnostics.orientation}</span>
              </div>
            )}
          </div>
        )}

        <div className="result-summary">
          {isNotFlag ? (
            <div className="alert alert--warning">
              <h3>No Country Flag Detected</h3>
              <p>{result.message}</p>
              <p className="alert__sub">{result.explanation}</p>
              <div className="result-actions-inline">
                <button type="button" className="btn btn--primary" onClick={onResetAll}>
                  Upload Another Image
                </button>
              </div>
            </div>
          ) : (
            <>
              <div className="prediction-headline">
                <div>
                  <p className="prediction-label">Predicted Country</p>
                  <h3 className="prediction-country">
                    {result.predicted_country}
                    {result.country_code && (
                      <span className="country-code-badge">{result.country_code}</span>
                    )}
                  </h3>
                </div>
                <div className="prediction-confidence-block">
                  <p className="prediction-label">Estimated Confidence</p>
                  <p className="prediction-confidence-num">{result.confidence_percent}%</p>
                </div>
              </div>

              <div className="confidence-bar" aria-hidden="true">
                <div
                  className={`confidence-bar__fill ${
                    isLowConfidence ? 'confidence-bar__fill--low' : ''
                  }`}
                  style={{ width: `${Math.min(100, Math.max(4, result.confidence_percent))}%` }}
                />
              </div>
              <p className="confidence-disclaimer">{result.confidence_note}</p>

              {isLowConfidence && result.uncertainty_warning && (
                <div className="alert alert--warning" role="status">
                  <strong>Uncertainty Warning:</strong> {result.uncertainty_warning}
                </div>
              )}

              <div className="confirmation-box">
                {confirmationState === 'confirmed' ? (
                  <div className="confirmed-banner" role="status">
                    <div className="confirmed-banner__icon" aria-hidden="true">
                      ✓
                    </div>
                    <div>
                      <p className="confirmed-banner__text">
                        Thank you for confirming! The identified country is{' '}
                        <strong>{result.predicted_country}</strong>.
                      </p>
                      <button
                        type="button"
                        className="btn btn--secondary btn--sm"
                        onClick={onResetAll}
                      >
                        Identify Another Flag
                      </button>
                    </div>
                  </div>
                ) : (
                  <>
                    <p className="confirmation-message">{result.message}</p>
                    <div className="confirmation-buttons">
                      <button
                        type="button"
                        className="btn btn--success"
                        onClick={onConfirmYes}
                      >
                        YES, THIS IS CORRECT
                      </button>
                      <button
                        type="button"
                        className="btn btn--outline-danger"
                        onClick={onConfirmNo}
                      >
                        NO, TRY AGAIN
                      </button>
                    </div>
                  </>
                )}
              </div>
            </>
          )}
        </div>
      </div>

      {!isNotFlag && (
        <div className="analysis-details">
          <div className="analysis-block">
            <h4>Why the AI Identified {result.predicted_country}</h4>
            <p>{result.explanation}</p>

            {result.similar_flag_note && (
              <div className="similar-note">
                <strong>Visually Similar Flags Note:</strong> {result.similar_flag_note}
              </div>
            )}
          </div>

          {details && (
            <div className="trait-grid" aria-label="Matched Flag Visual Traits">
              <div className="trait-item">
                <span className="trait-item__label">Main Colors</span>
                <span className="trait-item__value">{details.colors.join(', ')}</span>
              </div>
              <div className="trait-item">
                <span className="trait-item__label">Pattern</span>
                <span className="trait-item__value">{details.pattern}</span>
              </div>
              <div className="trait-item">
                <span className="trait-item__label">Stripes</span>
                <span className="trait-item__value">{details.stripes}</span>
              </div>
              <div className="trait-item">
                <span className="trait-item__label">Symbols &amp; Stars</span>
                <span className="trait-item__value">
                  {details.symbols !== 'none' ? details.symbols : 'No central emblem or stars'}
                </span>
              </div>
            </div>
          )}

          {candidates.length > 1 && (
            <div className="candidates-block">
              <h4>Top Model Candidates (Actual CLIP Similarity Ranking)</h4>
              <ul className="candidates-list">
                {candidates.slice(0, 4).map((cand, index) => (
                  <li key={cand.code} className="candidate-row">
                    <span className="candidate-row__rank">#{index + 1}</span>
                    <span className="candidate-row__name">
                      {cand.country} <small>({cand.code})</small>
                    </span>
                    <span className="candidate-row__bar-wrap" aria-hidden="true">
                      <span
                        className="candidate-row__bar"
                        style={{ width: `${Math.min(100, Math.max(2, cand.confidence_percent))}%` }}
                      />
                    </span>
                    <span className="candidate-row__score">
                      {cand.confidence_percent}%{' '}
                      <small title="Raw CLIP cosine similarity">(cos {cand.raw_cosine_similarity})</small>
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
