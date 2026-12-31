import React, { useRef, useState } from 'react';
import { validateImageFile } from '../services/api';

function formatBytes(bytes) {
  if (!bytes && bytes !== 0) return '';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function UploadZone({
  selectedFile,
  previewUrl,
  imageDimensions,
  isLoading,
  validationError,
  onSelectFile,
  onClearFile,
  onIdentify,
}) {
  const fileInputRef = useRef(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleFiles = (files) => {
    if (!files || files.length === 0) return;
    const file = files[0];
    const error = validateImageFile(file);
    onSelectFile(file, error);
  };

  const handleInputChange = (event) => {
    handleFiles(event.target.files);
    // Reset input value so re-selecting the same file after clearing still triggers onChange.
    event.target.value = '';
  };

  const handleDragOver = (event) => {
    event.preventDefault();
    event.stopPropagation();
    if (!isLoading) {
      setIsDragging(true);
    }
  };

  const handleDragLeave = (event) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
    if (isLoading) return;
    handleFiles(event.dataTransfer.files);
  };

  const openFilePicker = () => {
    if (!isLoading && fileInputRef.current) {
      fileInputRef.current.click();
    }
  };

  return (
    <section className="card upload-card" aria-label="Flag Image Upload">
      <div className="card__header">
        <span className="section-kicker">Step 1 — Upload Local Image</span>
        <h2 className="card__title">Upload a Country Flag Image</h2>
        <p className="card__subtitle">
          Drag and drop a flag image from your device or browse files directly. Supports JPG, JPEG,
          PNG, and WEBP (up to 15 MB).
        </p>
      </div>

      <input
        ref={fileInputRef}
        type="file"
        accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
        className="sr-only"
        onChange={handleInputChange}
        disabled={isLoading}
        aria-label="Browse flag image from device"
      />

      {!previewUrl ? (
        <div
          className={`dropzone ${isDragging ? 'dropzone--active' : ''} ${
            validationError ? 'dropzone--error' : ''
          }`}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onClick={openFilePicker}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              openFilePicker();
            }
          }}
        >
          <div className="dropzone__icon" aria-hidden="true">
            <svg viewBox="0 0 48 48" fill="none">
              <circle cx="24" cy="24" r="22" fill="#EFF6FF" stroke="#BFDBFE" strokeWidth="1.5" />
              <path
                d="M24 31V17M24 17L18.5 22.5M24 17L29.5 22.5"
                stroke="#1D4ED8"
                strokeWidth="2.4"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <path
                d="M15 32.5H33"
                stroke="#64748B"
                strokeWidth="2"
                strokeLinecap="round"
              />
            </svg>
          </div>

          <h3 className="dropzone__title">
            {isDragging ? 'Drop your flag image here' : 'Drag & drop a flag image here'}
          </h3>
          <p className="dropzone__hint">or select an image directly from your computer or phone</p>

          <button
            type="button"
            className="btn btn--secondary"
            onClick={(e) => {
              e.stopPropagation();
              openFilePicker();
            }}
            disabled={isLoading}
          >
            Browse Image
          </button>

          <div className="format-badges" aria-label="Supported formats">
            <span className="format-badge">JPG</span>
            <span className="format-badge">JPEG</span>
            <span className="format-badge">PNG</span>
            <span className="format-badge">WEBP</span>
          </div>
        </div>
      ) : (
        <div className="preview-panel">
          <div className={`preview-stage ${isLoading ? 'preview-stage--scanning' : ''}`}>
            <img
              src={previewUrl}
              alt="Uploaded flag preview"
              className="preview-stage__img"
            />
            {isLoading && (
              <div className="scan-overlay" aria-live="polite">
                <div className="scan-line" />
                <div className="scan-badge">
                  <span className="spinner" aria-hidden="true" />
                  <span>Analyzing Flag with CLIP AI...</span>
                </div>
              </div>
            )}
          </div>

          <div className="preview-meta">
            <div className="preview-meta__info">
              <p className="preview-meta__filename" title={selectedFile?.name}>
                {selectedFile?.name}
              </p>
              <p className="preview-meta__details">
                {formatBytes(selectedFile?.size)}
                {imageDimensions ? ` • ${imageDimensions.width} × ${imageDimensions.height} px` : ''}
              </p>
            </div>

            <div className="preview-meta__actions">
              <button
                type="button"
                className="btn btn--ghost"
                onClick={openFilePicker}
                disabled={isLoading}
              >
                Browse Image
              </button>
              <button
                type="button"
                className="btn btn--ghost"
                onClick={onClearFile}
                disabled={isLoading}
              >
                Remove
              </button>
            </div>
          </div>
        </div>
      )}

      {validationError && (
        <div className="alert alert--error" role="alert">
          <strong>Upload Notice:</strong> {validationError}
        </div>
      )}

      <div className="upload-actions">
        <button
          type="button"
          className="btn btn--primary btn--lg"
          onClick={onIdentify}
          disabled={!selectedFile || Boolean(validationError) || isLoading}
        >
          {isLoading ? (
            <>
              <span className="spinner spinner--light" aria-hidden="true" />
              Identifying Flag...
            </>
          ) : (
            'Identify Flag'
          )}
        </button>

        {isLoading && (
          <p className="loading-note">
            Running CPU multi-view visual comparison across 195 country flag profiles. If the
            server just started, initial model warmup can take up to 20–30 seconds.
          </p>
        )}
      </div>
    </section>
  );
}
