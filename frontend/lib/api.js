/**
 * API client for interacting with the FastAPI Advance RAG backend.
 */

const getApiBaseUrl = () => {
  if (typeof window !== 'undefined') {
    let customUrl = localStorage.getItem('advance_rag_api_url');
    if (customUrl) {
      customUrl = customUrl.replace(/\/+$/, '');
      // Strip any accidental trailing /api/v1 or /v1 suffixes
      customUrl = customUrl.replace(/\/api\/v1\/?$/, '').replace(/\/v1\/?$/, '');
      return customUrl;
    }
  }
  return process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';
};

export async function fetchStatus() {
  const baseUrl = getApiBaseUrl();
  try {
    const res = await fetch(`${baseUrl}/api/indexing/status`, {
      method: 'GET',
      headers: { 'Content-Type': 'application/json' },
    });
    if (!res.ok) {
      throw new Error(`Server returned status ${res.status}`);
    }
    return await res.json();
  } catch (err) {
    // If direct fetch fails, try Next.js proxy fallback
    try {
      const fallbackRes = await fetch('/api/indexing/status');
      if (fallbackRes.ok) return await fallbackRes.json();
    } catch {}
    // Try legacy /status fallback
    try {
      const legacyRes = await fetch(`${baseUrl}/status`);
      if (legacyRes.ok) return await legacyRes.json();
    } catch {}
    throw new Error(`FastAPI backend is offline (${baseUrl}). Please start backend with: uvicorn main:app --reload --port 8000`);
  }
}

export async function indexUrl(url) {
  const baseUrl = getApiBaseUrl();
  const trimmedUrl = url.trim();

  let res;
  try {
    res = await fetch(`${baseUrl}/api/indexing/url`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url: trimmedUrl }),
    });
  } catch (err) {
    // Try Next.js proxy fallback
    try {
      res = await fetch('/api/indexing/url', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url: trimmedUrl }),
      });
    } catch (fallbackErr) {
      throw new Error(`Cannot connect to FastAPI backend at ${baseUrl}. Ensure backend server is running.`);
    }
  }

  const data = await res.json().catch(() => ({ detail: 'Invalid JSON response from server' }));
  if (!res.ok) {
    throw new Error(data.detail || `Failed to index webpage (${res.status})`);
  }
  return data;
}

export async function askQuestion(question) {
  const baseUrl = getApiBaseUrl();
  const trimmedQ = question.trim();

  let res;
  try {
    res = await fetch(`${baseUrl}/api/query`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: trimmedQ }),
    });
  } catch (err) {
    // Try Next.js proxy fallback
    try {
      res = await fetch('/api/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: trimmedQ }),
      });
    } catch (fallbackErr) {
      throw new Error(`Cannot connect to FastAPI backend at ${baseUrl}. Ensure backend server is running.`);
    }
  }

  const data = await res.json().catch(() => ({ detail: 'Invalid JSON response from server' }));
  if (!res.ok) {
    throw new Error(data.detail || `Query failed with status ${res.status}`);
  }
  return data;
}

export { getApiBaseUrl };
