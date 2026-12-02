import { useEffect, useState } from 'react';
import { Check, Code2, Copy, Loader2, PlugZap, Settings, X, AlertCircle, CheckCircle2 } from 'lucide-react';
import type { SheetsConfig } from '../types/acoustic';
import { APPS_SCRIPT_CODE_GS, testSheetsConnection } from '../services/sheetsService';

interface SheetsConfigModalProps {
  isOpen: boolean;
  config: SheetsConfig;
  onClose: () => void;
  onSaveConfig: (nextConfig: SheetsConfig) => void;
}

export function SheetsConfigModal({
  isOpen,
  config,
  onClose,
  onSaveConfig,
}: SheetsConfigModalProps) {
  const [modalTab, setModalTab] = useState<'config' | 'guide'>('config');
  const [url, setUrl] = useState(config.webAppUrl);
  const [autoSync, setAutoSync] = useState(config.autoSync);
  const [defaultNotes, setDefaultNotes] = useState(config.defaultNotes);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<{ ok: boolean; message: string } | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (isOpen) {
      setUrl(config.webAppUrl);
      setAutoSync(config.autoSync);
      setDefaultNotes(config.defaultNotes);
      setTestResult(null);
    }
  }, [isOpen, config]);

  if (!isOpen) return null;

  async function handleTestConnection() {
    setTesting(true);
    setTestResult(null);
    const res = await testSheetsConnection(url);
    setTestResult({ ok: res.ok, message: res.message });
    setTesting(false);
    if (res.ok) {
      onSaveConfig({
        webAppUrl: url.trim(),
        autoSync,
        defaultNotes,
        lastTestedAt: new Date().toISOString(),
        lastTestOk: true,
      });
    }
  }

  function handleSave() {
    onSaveConfig({
      webAppUrl: url.trim(),
      autoSync,
      defaultNotes,
      lastTestedAt: testResult ? new Date().toISOString() : config.lastTestedAt,
      lastTestOk: testResult ? testResult.ok : config.lastTestOk,
    });
    onClose();
  }

  async function handleCopyCode() {
    try {
      await navigator.clipboard.writeText(APPS_SCRIPT_CODE_GS);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      const el = document.createElement('textarea');
      el.value = APPS_SCRIPT_CODE_GS;
      document.body.appendChild(el);
      el.select();
      document.execCommand('copy');
      document.body.removeChild(el);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  }

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="sheets-modal-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#0F172A]/45 p-4"
    >
      <div className="bg-white border border-[#E2E8F0] rounded-xl w-full max-w-2xl max-h-[90vh] flex flex-col overflow-hidden">
        {/* Modal Header */}
        <div className="flex items-center justify-between gap-4 px-5 py-4 border-b border-[#E2E8F0]">
          <div>
            <h2 id="sheets-modal-title" className="text-base font-semibold text-[#0F172A]">
              Pengaturan API Google Sheets
            </h2>
            <p className="text-xs text-[#64748B] mt-0.5">
              Hubungkan AcousticLab ke Google Sheets via Apps Script Web App URL (aman dari CORS preflight).
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Tutup dialog pengaturan API"
            className="p-1.5 text-[#64748B] hover:text-[#0F172A] rounded-lg"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Modal Sub-tabs */}
        <div className="flex items-center gap-1 px-5 pt-3 border-b border-[#E2E8F0] bg-[#F8FAFC]">
          <button
            type="button"
            onClick={() => setModalTab('config')}
            className={`inline-flex items-center gap-1.5 px-3 py-2 text-xs font-semibold border-b-2 transition-colors whitespace-nowrap ${
              modalTab === 'config'
                ? 'border-[#4F46E5] text-[#4F46E5]'
                : 'border-transparent text-[#64748B] hover:text-[#0F172A]'
            }`}
          >
            <Settings className="w-3.5 h-3.5" />
            URL &amp; Auto-Sync
          </button>
          <button
            type="button"
            onClick={() => setModalTab('guide')}
            className={`inline-flex items-center gap-1.5 px-3 py-2 text-xs font-semibold border-b-2 transition-colors whitespace-nowrap ${
              modalTab === 'guide'
                ? 'border-[#4F46E5] text-[#4F46E5]'
                : 'border-transparent text-[#64748B] hover:text-[#0F172A]'
            }`}
          >
            <Code2 className="w-3.5 h-3.5" />
            Kode Apps Script (Code.gs)
          </button>
        </div>

        {/* Modal Body */}
        <div className="p-5 overflow-y-auto flex-1 space-y-4">
          {modalTab === 'config' ? (
            <>
              <div className="space-y-1.5">
                <label htmlFor="webapp-url-input" className="block text-xs font-semibold text-[#0F172A]">
                  Google Apps Script Web App URL
                </label>
                <input
                  id="webapp-url-input"
                  type="url"
                  value={url}
                  onChange={(e) => setUrl(e.target.value)}
                  placeholder="https://script.google.com/macros/s/AKfycb.../exec"
                  className="w-full rounded-lg border border-[#E2E8F0] bg-white px-3 py-2 text-xs tabular-mono text-[#0F172A] placeholder:text-[#64748B] focus:outline-none focus:border-[#4F46E5]"
                />
                <p className="text-[11px] text-[#64748B]">
                  Tersimpan di <span className="tabular-mono">localStorage</span>. Permintaan POST dikirim dengan header{' '}
                  <span className="tabular-mono">Content-Type: text/plain;charset=utf-8</span> agar bebas preflight CORS.
                </p>
              </div>

              <div className="flex items-start justify-between gap-4 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] p-3.5">
                <div>
                  <label htmlFor="autosync-toggle" className="text-xs font-semibold text-[#0F172A] block">
                    Auto-Sync ke Google Sheets
                  </label>
                  <p className="text-[11px] text-[#64748B] mt-0.5">
                    Kirim baris analisis otomatis ke Spreadsheet setiap kali analisis audio selesai dijalankan.
                  </p>
                </div>
                <input
                  id="autosync-toggle"
                  type="checkbox"
                  checked={autoSync}
                  onChange={(e) => setAutoSync(e.target.checked)}
                  className="mt-0.5 h-4 w-4 accent-[#4F46E5] cursor-pointer shrink-0"
                />
              </div>

              <div className="space-y-1.5">
                <label htmlFor="default-notes-input" className="block text-xs font-semibold text-[#0F172A]">
                  Catatan / Lokasi Pengujian Bawaan (Opsional)
                </label>
                <input
                  id="default-notes-input"
                  type="text"
                  value={defaultNotes}
                  onChange={(e) => setDefaultNotes(e.target.value)}
                  placeholder="Area Generator Gedung D4 / Ruang Pompa"
                  className="w-full rounded-lg border border-[#E2E8F0] bg-white px-3 py-2 text-xs text-[#0F172A] placeholder:text-[#64748B] focus:outline-none focus:border-[#4F46E5]"
                />
              </div>

              <div className="flex flex-wrap items-center gap-3 pt-1">
                <button
                  type="button"
                  disabled={testing || !url.trim()}
                  onClick={handleTestConnection}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold text-[#0F172A] bg-white hover:bg-[#F8FAFC] disabled:opacity-45 border border-[#E2E8F0] rounded-lg transition-colors whitespace-nowrap"
                >
                  {testing ? <Loader2 className="w-3.5 h-3.5 animate-spin text-[#4F46E5]" /> : <PlugZap className="w-3.5 h-3.5 text-[#4F46E5]" />}
                  Uji Koneksi
                </button>
                <button
                  type="button"
                  onClick={() => setModalTab('guide')}
                  className="text-xs font-semibold text-[#4F46E5] hover:text-[#4338CA] hover:underline"
                >
                  Lihat Panduan &amp; Kode Apps Script (Code.gs) →
                </button>
              </div>

              {testResult && (
                <div
                  role="status"
                  className={`flex items-start gap-2 rounded-lg border px-3 py-2.5 text-xs ${
                    testResult.ok
                      ? 'border-[#A7F3D0] bg-[#ECFDF5] text-[#059669]'
                      : 'border-[#FECACA] bg-[#FEF2F2] text-[#DC2626]'
                  }`}
                >
                  {testResult.ok ? (
                    <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
                  ) : (
                    <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                  )}
                  <span>{testResult.message}</span>
                </div>
              )}
            </>
          ) : (
            <div className="space-y-4">
              <ol className="list-decimal list-inside space-y-1.5 text-xs text-[#0F172A] leading-relaxed bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg p-4">
                <li>
                  Buka Google Sheets, lalu klik menu <strong>Extensions &rarr; Apps Script</strong>.
                </li>
                <li>
                  Hapus isi editor <span className="tabular-mono">Code.gs</span>, tempel seluruh kode di bawah ini, lalu simpan.
                </li>
                <li>
                  Klik <strong>Deploy &rarr; New deployment &rarr; Web app</strong>.
                </li>
                <li>
                  Pilih <strong>Execute as: Me</strong> dan <strong>Who has access: Anyone</strong>, klik <strong>Deploy</strong>, lalu salin Web App URL ke tab <em>URL &amp; Auto-Sync</em>.
                </li>
              </ol>

              <div className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-[#0F172A] tabular-mono">Code.gs (12 Kolom JSON Datar)</span>
                  <button
                    type="button"
                    onClick={handleCopyCode}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-white bg-[#4F46E5] hover:bg-[#4338CA] rounded-lg transition-colors whitespace-nowrap"
                  >
                    {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                    {copied ? 'Kode Tersalin' : 'Salin Kode'}
                  </button>
                </div>
                <pre className="rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] p-3 text-[11px] leading-relaxed tabular-mono text-[#0F172A] overflow-x-auto max-h-72">
                  <code>{APPS_SCRIPT_CODE_GS}</code>
                </pre>
              </div>
            </div>
          )}
        </div>

        {/* Modal Footer */}
        <div className="flex items-center justify-end gap-2 px-5 py-3.5 border-t border-[#E2E8F0] bg-[#F8FAFC]">
          <button
            type="button"
            onClick={onClose}
            className="px-3.5 py-2 text-xs font-medium text-[#64748B] hover:text-[#0F172A] rounded-lg transition-colors"
          >
            Batal
          </button>
          <button
            type="button"
            onClick={handleSave}
            className="px-4 py-2 text-xs font-semibold text-white bg-[#4F46E5] hover:bg-[#4338CA] rounded-lg transition-colors whitespace-nowrap"
          >
            Simpan Pengaturan
          </button>
        </div>
      </div>
    </div>
  );
}
