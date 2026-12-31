import React from 'react';

const USAGE_STEPS = [
  {
    number: 1,
    title: 'Open the Flag Identifying website.',
    detail:
      'Navigate to the main Flag Identification page where the AI upload panel is located.',
  },
  {
    number: 2,
    title: 'Click the Browse Image button.',
    detail:
      'Or drag and drop an image file directly from your folder onto the upload dropzone.',
  },
  {
    number: 3,
    title: 'Select a flag image from your computer or mobile device.',
    detail:
      'Choose a local JPG, JPEG, PNG, or WEBP file directly from your device storage.',
  },
  {
    number: 4,
    title: 'Preview the uploaded image.',
    detail:
      'Verify that the flag is clearly visible, right-side up or framed cleanly, before running AI analysis.',
  },
  {
    number: 5,
    title: 'Click Identify Flag.',
    detail:
      'Submits your uploaded image safely to the FastAPI backend running openai/clip-vit-base-patch32.',
  },
  {
    number: 6,
    title: 'Wait while the AI analyzes the image.',
    detail:
      'The backend preprocesses multi-view crops and compares visual similarity against all 195 country flag profiles.',
  },
  {
    number: 7,
    title: 'View the predicted country name and confidence percentage.',
    detail:
      'Inspect the top predicted country, estimated confidence percentage, visual explanation, and similar-flag alternatives.',
  },
  {
    number: 8,
    title: 'Confirm whether the displayed country is correct.',
    detail:
      'Click "YES, THIS IS CORRECT" to confirm the match, or "NO, TRY AGAIN" if it does not match your flag.',
  },
  {
    number: 9,
    title: 'If the prediction is incorrect, upload another image and try again.',
    detail:
      'Try uploading a clearer, tighter crop or higher-contrast photo without obstructions.',
  },
];

const GUIDELINES = [
  'Use clear flag images.',
  'Avoid extremely blurry images.',
  'Avoid images with too much obstruction.',
  'Upload supported image formats (JPG, JPEG, PNG, WEBP).',
  'Make sure the flag is visible.',
  'Predictions are AI-generated estimates and may not always be accurate.',
];

export default function InstructionsPage({ onBackHome }) {
  return (
    <main className="page">
      <section className="hero hero--compact">
        <div className="container hero__inner">
          <div className="hero__badge">User Guide &amp; Best Practices</div>
          <h1 className="hero__title">HOW TO USE FLAG IDENTIFYING</h1>
          <p className="hero__subtitle">
            Follow these nine simple steps to upload a country flag image and interpret AI
            predictions accurately.
          </p>
        </div>
      </section>

      <div className="container main-stack">
        <section className="card" aria-label="Step-by-step instructions">
          <div className="card__header">
            <span className="section-kicker">Step-by-Step Guide</span>
            <h2 className="card__title">Identifying a Country Flag in 9 Steps</h2>
          </div>

          <ol className="steps-grid">
            {USAGE_STEPS.map((step) => (
              <li key={step.number} className="step-item">
                <span className="step-item__badge" aria-hidden="true">
                  Step {step.number}
                </span>
                <h3 className="step-item__title">
                  Step {step.number}: {step.title}
                </h3>
                <p className="step-item__detail">{step.detail}</p>
              </li>
            ))}
          </ol>
        </section>

        <div className="two-col-grid">
          <section className="card" aria-label="Image quality guidelines">
            <div className="card__header">
              <span className="section-kicker">Best Practices</span>
              <h2 className="card__title">Tips for Better Accuracy</h2>
            </div>

            <ul className="checklist">
              {GUIDELINES.map((item) => (
                <li key={item} className="checklist__item">
                  <span className="checklist__dot" aria-hidden="true">
                    •
                  </span>
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          </section>

          <section className="card card--accent" aria-label="Confidence percentage explanation">
            <div className="card__header">
              <span className="section-kicker">Understanding AI Scores</span>
              <h2 className="card__title">Confidence Is Not a Guarantee</h2>
            </div>

            <p className="body-copy">
              The displayed confidence percentage is calculated from the{' '}
              <code>openai/clip-vit-base-patch32</code> model&apos;s relative image-to-text cosine
              similarity across 195 country descriptions. It is an{' '}
              <strong>AI-generated estimate</strong>, not a calibrated statistical probability or a
              guarantee of correctness.
            </p>
            <p className="body-copy">
              Visually similar flags—such as <strong>Romania and Chad</strong>,{' '}
              <strong>Indonesia and Monaco</strong>, <strong>Ireland and Ivory Coast</strong>, or{' '}
              <strong>Australia and New Zealand</strong>—as well as heavy waving folds, small
              emblems, screen glare, or shadows can cause an incorrect flag to receive moderate or
              even high similarity scores. Always review the visual explanation and runner-up
              candidates before confirming.
            </p>
          </section>
        </div>

        <div className="page-footer-cta">
          <button type="button" className="btn btn--primary btn--lg" onClick={onBackHome}>
            ← Back to Home
          </button>
        </div>
      </div>
    </main>
  );
}
