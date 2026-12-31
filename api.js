/**
 * API client for communicating with the FLAG IDENTIFYING FastAPI backend.
 * Strictly handles direct file uploads (FormData) and health checks — no external URL fetching.
 */

const RAW_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ||
  (import.meta.env.DEV ? 'http://127.0.0.1:8000' : '');

export const API_BASE_URL = RAW_BASE_URL.replace(/\/+$/, '');

export const SUPPORTED_IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.webp'];
export const SUPPORTED_MIME_TYPES = ['image/jpeg', 'image/png', 'image/webp'];
export const MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024; // 15 MB

function buildUrl(path) {
  if (!API_BASE_URL) {
    return path;
  }
  return `${API_BASE_URL}${path}`;
}

export function validateImageFile(file) {
  if (!file) {
    return 'Please select an image file from your device.';
  }

  if (file.size === 0) {
    return 'The selected file is empty (0 bytes). Please choose a valid flag image.';
  }

  if (file.size > MAX_FILE_SIZE_BYTES) {
    return 'This image exceeds the 15 MB size limit. Please upload a smaller image file.';
  }

  const lowerName = (file.name || '').toLowerCase();
  const hasValidExt = SUPPORTED_IMAGE_EXTENSIONS.some((ext) => lowerName.endsWith(ext));
  const hasValidMime = file.type ? SUPPORTED_MIME_TYPES.includes(file.type.toLowerCase()) : false;

  if (!hasValidExt && !hasValidMime) {
    return 'Unsupported file format. Please upload a JPG, JPEG, PNG, or WEBP image.';
  }

  if (file.type && !file.type.toLowerCase().startsWith('image/')) {
    return 'The selected file does not appear to be an image. Please upload JPG, JPEG, PNG, or WEBP.';
  }

  return null;
}

export async function checkBackendHealth(signal) {
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), 6000);

  if (signal) {
    signal.addEventListener('abort', () => controller.abort(), { once: true });
  }

  try {
    const response = await fetch(buildUrl('/health'), {
      method: 'GET',
      signal: controller.signal,
      headers: { Accept: 'application/json' },
    });

    if (!response.ok) {
      throw new Error(`Health check returned HTTP ${response.status}`);
    }

    return await response.json();
  } finally {
    window.clearTimeout(timeoutId);
  }
}

export async function identifyFlagImage(file) {
  const validationError = validateImageFile(file);
  if (validationError) {
    throw new Error(validationError);
  }

  const formData = new FormData();
  formData.append('file', file, file.name);

  const controller = new AbortController();
  // Allow generous 90s timeout in case the server is completing initial CLIP model warmup.
  const timeoutId = window.setTimeout(() => controller.abort(), 90000);

  try {
    const response = await fetch(buildUrl('/identify'), {
      method: 'POST',
      body: formData,
      signal: controller.signal,
    });

    let payload = null;
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }

    if (!response.ok) {
      const serverMessage =
        (payload && (payload.detail || payload.message)) ||
        `Server returned status ${response.status}. Please try again in a moment.`;
      throw new Error(serverMessage);
    }

    return payload;
  } catch (err) {
    if (err && err.name === 'AbortError') {
      throw new Error(
        'The request timed out while the AI model was processing or warming up. Please try again.'
      );
    }
    if (err instanceof TypeError) {
      throw new Error(
        'Unable to reach the FLAG IDENTIFYING backend server. Please verify the API server is running.'
      );
    }
    throw err;
  } finally {
    window.clearTimeout(timeoutId);
  }
}
