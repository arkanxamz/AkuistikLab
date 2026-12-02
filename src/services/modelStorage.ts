import {
  V2_FEATURE_COUNT,
  V2_MODEL_VERSION,
  type StoredExternalModel,
} from '../types/acoustic';
import { isValidV2CachedModel, validateExternalRfModelJson } from '../ml/randomForest';

const DB_NAME = 'acousticlab_models_db';
const DB_VERSION = 1;
const STORE_NAME = 'external_models';
const ACTIVE_MODEL_KEY = 'active_urbansound8k_rf';

function openModelsDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB tidak tersedia pada lingkungan browser ini.'));
      return;
    }

    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('Gagal membuka IndexedDB.'));
  });
}

export async function saveExternalModelToIdb(payload: StoredExternalModel): Promise<void> {
  const db = await openModelsDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    const store = tx.objectStore(STORE_NAME);
    store.put(payload, ACTIVE_MODEL_KEY);
    tx.oncomplete = () => {
      db.close();
      resolve();
    };
    tx.onerror = () => {
      db.close();
      reject(tx.error ?? new Error('Gagal menyimpan model JSON ke IndexedDB.'));
    };
  });
}

export async function loadExternalModelFromIdb(): Promise<StoredExternalModel | null> {
  if (typeof indexedDB === 'undefined') return null;
  try {
    const db = await openModelsDb();
    return await new Promise<StoredExternalModel | null>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const store = tx.objectStore(STORE_NAME);
      const req = store.get(ACTIVE_MODEL_KEY);
      req.onsuccess = () => {
        const res = req.result as StoredExternalModel | undefined;
        resolve(res && res.model && Array.isArray(res.model.trees) ? res : null);
      };
      req.onerror = () => reject(req.error ?? new Error('Gagal membaca model dari IndexedDB.'));
      tx.oncomplete = () => db.close();
      tx.onerror = () => db.close();
    });
  } catch {
    return null;
  }
}

export async function clearExternalModelFromIdb(): Promise<void> {
  if (typeof indexedDB === 'undefined') return;
  try {
    const db = await openModelsDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      store.delete(ACTIVE_MODEL_KEY);
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        reject(tx.error ?? new Error('Gagal menghapus model dari IndexedDB.'));
      };
    });
  } catch {
    // Ignore cleanup errors
  }
}

/**
 * Fetches the latest UrbanSound8K V2 (48-feature) Random Forest model from the Apps Script cloud endpoint,
 * validates it strictly, and persists it into IndexedDB.
 */
export async function fetchAndCacheCloudModelV2(
  sheetsApiUrl: string,
): Promise<{ ok: true; stored: StoredExternalModel } | { ok: false; error: string }> {
  const trimmed = sheetsApiUrl.trim();
  if (!trimmed) {
    return { ok: false, error: 'URL Apps Script kosong.' };
  }

  const separator = trimmed.includes('?') ? '&' : '?';
  const modelUrl = `${trimmed}${separator}action=model`;

  try {
    const response = await fetch(modelUrl, { method: 'GET' });
    if (!response.ok) {
      return { ok: false, error: `HTTP ${response.status} saat mengunduh model V2 dari cloud.` };
    }

    const text = await response.text();
    let rawJson: unknown;
    try {
      rawJson = JSON.parse(text);
    } catch {
      return { ok: false, error: 'Respons ?action=model bukan JSON valid.' };
    }

    const validated = validateExternalRfModelJson(rawJson);
    if (!validated.ok) {
      return { ok: false, error: validated.error };
    }

    const model = validated.model;
    const stored: StoredExternalModel = {
      version: model.version || V2_MODEL_VERSION,
      feature_count: model.feature_count || V2_FEATURE_COUNT,
      fileName: `${model.version || V2_MODEL_VERSION}.json`,
      loadedAt: new Date().toISOString(),
      source: 'cloud',
      model,
    };

    try {
      await saveExternalModelToIdb(stored);
    } catch {
      // Allow in-memory usage even if IndexedDB write is blocked in private mode
    }

    return { ok: true, stored };
  } catch (err) {
    return {
      ok: false,
      error: err instanceof Error ? `Gagal mengunduh model V2: ${err.message}` : 'Gagal mengunduh model V2.',
    };
  }
}

/**
 * Loads the active V2 model from IndexedDB.
 * Strictly verifies `cached.version === 'urbansound8k-rf-v2-48feat' && cached.feature_count === 48`.
 * If missing or stale (e.g., V1 32-feature cache), automatically discards the old cache and
 * fetches the V2 model fresh from `sheetsApiUrl + '?action=model'`, then caches it in IndexedDB.
 */
export async function loadOrAutoRefreshModelV2(sheetsApiUrl: string): Promise<{
  stored: StoredExternalModel | null;
  source: 'idb_v2' | 'cloud_refreshed' | 'fallback_local';
  invalidatedStaleCache: boolean;
  error?: string;
}> {
  const cached = await loadExternalModelFromIdb();

  if (cached && isValidV2CachedModel(cached)) {
    const checked = validateExternalRfModelJson(cached.model);
    if (checked.ok) {
      return {
        stored: {
          ...cached,
          model: checked.model,
        },
        source: 'idb_v2',
        invalidatedStaleCache: false,
      };
    }
  }

  let invalidatedStaleCache = false;
  if (cached) {
    // Discard stale V1 (32-feature) or mismatched cache automatically
    await clearExternalModelFromIdb();
    invalidatedStaleCache = true;
  }

  const fetched = await fetchAndCacheCloudModelV2(sheetsApiUrl);
  if (fetched.ok) {
    return {
      stored: fetched.stored,
      source: 'cloud_refreshed',
      invalidatedStaleCache,
    };
  }

  return {
    stored: null,
    source: 'fallback_local',
    invalidatedStaleCache,
    error: fetched.error,
  };
}
