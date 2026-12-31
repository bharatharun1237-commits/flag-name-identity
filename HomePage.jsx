import React, { useEffect, useRef, useState } from 'react';
import ResultCard from '../components/ResultCard';
import UploadZone from '../components/UploadZone';
import { identifyFlagImage } from '../services/api';

export default function HomePage({ onNavigate }) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const [imageDimensions, setImageDimensions] = useState(null);
  const [validationError, setValidationError] = useState('');
  const [apiError, setApiError] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [confirmationState, setConfirmationState] = useState('pending'); // pending | confirmed
  const [retryNotice, setRetryNotice] = useState('');

  const resultSectionRef = useRef(null);

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const clearSelection = () => {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    setSelectedFile(null);
    setPreviewUrl('');
    setImageDimensions(null);
    setValidationError('');
    setApiError('');
    setResult(null);
    setConfirmationState('pending');
  };

  const handleSelectFile = (file, error) => {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }

    setResult(null);
    setApiError('');
    setRetryNotice('');
    setConfirmationState('pending');

    if (error) {
      setSelectedFile(null);
      setPreviewUrl('');
      setImageDimensions(null);
      setValidationError(error);
      return;
    }

    const objectUrl = URL.createObjectURL(file);
    setSelectedFile(file);
    setPreviewUrl(objectUrl);
    setValidationError('');
    setImageDimensions(null);

    const probe = new Image();
    probe.onload = () => {
      setImageDimensions({ width: probe.naturalWidth, height: probe.naturalHeight });
    };
    probe.onerror = () => {
      setImageDimensions(null);
    };
    probe.src = objectUrl;
  };

  const handleIdentify = async () => {
    if (!selectedFile || validationError || isLoading) return;

    setIsLoading(true);
    setApiError('');
    setRetryNotice('');
    setResult(null);
    setConfirmationState('pending');

    try {
      const response = await identifyFlagImage(selectedFile);
      setResult(response);
      window.setTimeout(() => {
        if (resultSectionRef.current) {
          resultSectionRef.current.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      }, 100);
    } catch (err) {
      setApiError(
        err?.message || 'Unable to process the uploaded image. Please try another flag image.'
      );
    } finally {
      setIsLoading(false);
    }
  };

  const handleConfirmYes = () => {
    setConfirmationState('confirmed');
  };

  const handleConfirmNo = () => {
    clearSelection();
    setRetryNotice(
      'Thank you for the feedback. Please upload another clear flag image (or a closer crop) and try identifying again.'
    );
  };

  const handleResetAll = () => {
    clearSelection();
    setRetryNotice('');
  };

  return (
    <main className="page">
      <section className="hero">
        <div className="container hero__inner">
          <div className="hero__badge">CLIP ViT-B/32 • 195 Countries Supported</div>
          <h1 className="hero__title">FLAG IDENTIFYING</h1>
          <p className="hero__subtitle">AI-Powered Country Flag Recognition System</p>
          <p className="hero__description">
            Upload a country flag image from your device to analyze its colors, patterns, and
            emblems with zero-shot CLIP vision intelligence across 195 sovereign nations.
          </p>
          <div className="hero__actions">
            <button
              type="button"
              className="btn btn--ghost-light"
              onClick={() => onNavigate('instructions')}
            >
              Read Step-by-Step Instructions →
            </button>
          </div>
        </div>
      </section>

      <div className="container main-stack">
        {retryNotice && (
          <div className="alert alert--info animate-fade-up" role="status">
            <strong>Ready for a New Image:</strong> {retryNotice}
          </div>
        )}

        <UploadZone
          selectedFile={selectedFile}
          previewUrl={previewUrl}
          imageDimensions={imageDimensions}
          isLoading={isLoading}
          validationError={validationError}
          onSelectFile={handleSelectFile}
          onClearFile={handleResetAll}
          onIdentify={handleIdentify}
        />

        {apiError && (
          <div className="alert alert--error animate-fade-up" role="alert">
            <strong>Identification Error:</strong> {apiError}
          </div>
        )}

        <div ref={resultSectionRef}>
          <ResultCard
            result={result}
            previewUrl={previewUrl}
            confirmationState={confirmationState}
            onConfirmYes={handleConfirmYes}
            onConfirmNo={handleConfirmNo}
            onResetAll={handleResetAll}
          />
        </div>
      </div>
    </main>
  );
}
