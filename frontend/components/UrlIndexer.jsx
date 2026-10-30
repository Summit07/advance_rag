'use client';

import React, { useState } from 'react';
import {
  Globe,
  ArrowRight,
  Loader2,
  CheckCircle2,
  AlertCircle,
  ExternalLink,
  Layers,
  Sparkles,
  Link2,
} from 'lucide-react';

const PRESETS = [
  {
    label: 'Wikipedia: Artificial Intelligence',
    url: 'https://en.wikipedia.org/wiki/Artificial_intelligence',
  },
  {
    label: 'Python Tutorial (Functions)',
    url: 'https://docs.python.org/3/tutorial/controlflow.html',
  },
  {
    label: 'FastAPI Tutorial',
    url: 'https://fastapi.tiangolo.com/tutorial/',
  },
];

export default function UrlIndexer({ status, onIndexSuccess, backendOnline }) {
  const [url, setUrl] = useState('');
  const [isIndexing, setIsIndexing] = useState(false);
  const [indexError, setIndexError] = useState(null);
  const [indexSuccess, setIndexSuccess] = useState(null);
  const [indexingStep, setIndexingStep] = useState(0);

  const steps = [
    'Scraping and cleaning HTML content...',
    'Chunking text with 120-word sliding window...',
    'Generating dense embeddings with MiniLM-L6-v2...',
    'Storing in ChromaDB & fitting TF-IDF keyword index...',
  ];

  const handleIndex = async (e) => {
    if (e) e.preventDefault();
    if (!url.trim()) return;

    setIsIndexing(true);
    setIndexError(null);
    setIndexSuccess(null);
    setIndexingStep(0);

    // Simulate animated step progression while network call executes
    const stepInterval = setInterval(() => {
      setIndexingStep((prev) => (prev < steps.length - 1 ? prev + 1 : prev));
    }, 1200);

    try {
      const { indexUrl } = await import('../lib/api');
      const result = await indexUrl(url);
      clearInterval(stepInterval);
      setIndexSuccess(result);
      if (onIndexSuccess) onIndexSuccess(result);
    } catch (err) {
      clearInterval(stepInterval);
      setIndexError(err.message || 'Failed to index website');
    } finally {
      setIsIndexing(false);
    }
  };

  const handleSelectPreset = (presetUrl) => {
    setUrl(presetUrl);
    setIndexError(null);
  };

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-5 backdrop-blur-xl shadow-xl">
      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-2.5">
          <div className="p-2 rounded-xl bg-indigo-500/10 border border-indigo-500/20 text-indigo-400">
            <Globe className="w-5 h-5" />
          </div>
          <div>
            <h2 className="text-base font-bold text-slate-100 flex items-center gap-2">
              Website Knowledge Base
            </h2>
            <p className="text-xs text-slate-400">
              Provide a public web page to index for hybrid RAG retrieval
            </p>
          </div>
        </div>
      </div>

      {/* URL Input Form */}
      <form onSubmit={handleIndex} className="space-y-3">
        <div className="relative">
          <div className="absolute inset-y-0 left-0 pl-3.5 flex items-center pointer-events-none text-slate-500">
            <Link2 className="w-4 h-4" />
          </div>
          <input
            type="url"
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            placeholder="https://en.wikipedia.org/wiki/..."
            required
            disabled={isIndexing}
            className="w-full pl-10 pr-4 py-2.5 text-sm rounded-xl border border-slate-700/80 bg-slate-950/80 text-slate-100 placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/50 focus:border-indigo-500 transition-all disabled:opacity-50"
          />
        </div>

        {/* Quick Presets */}
        <div className="flex flex-wrap items-center gap-1.5 pt-1">
          <span className="text-[11px] text-slate-400 font-medium mr-1 flex items-center gap-1">
            <Sparkles className="w-3 h-3 text-cyan-400" /> Presets:
          </span>
          {PRESETS.map((preset) => (
            <button
              key={preset.url}
              type="button"
              onClick={() => handleSelectPreset(preset.url)}
              disabled={isIndexing}
              className={`text-xs px-2.5 py-1 rounded-lg border transition-all ${
                url === preset.url
                  ? 'bg-indigo-600/30 border-indigo-500/50 text-indigo-200'
                  : 'bg-slate-800/60 border-slate-700/60 text-slate-300 hover:bg-slate-800 hover:text-white'
              }`}
            >
              {preset.label}
            </button>
          ))}
        </div>

        {/* Submit Button */}
        <button
          type="submit"
          disabled={isIndexing || !url.trim()}
          className="w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl font-semibold text-sm text-white bg-gradient-to-r from-indigo-600 via-indigo-500 to-cyan-500 hover:from-indigo-500 hover:to-cyan-400 active:scale-[0.99] shadow-lg shadow-indigo-600/20 disabled:opacity-50 disabled:pointer-events-none transition-all cursor-pointer"
        >
          {isIndexing ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>Indexing Corpus...</span>
            </>
          ) : (
            <>
              <span>Index Webpage</span>
              <ArrowRight className="w-4 h-4" />
            </>
          )}
        </button>
      </form>

      {/* Indexing Progress Indicator */}
      {isIndexing && (
        <div className="mt-4 p-3.5 rounded-xl border border-indigo-500/30 bg-indigo-950/30 text-indigo-200 animate-fadeIn">
          <div className="flex items-center gap-2 text-xs font-semibold mb-2">
            <Loader2 className="w-4 h-4 animate-spin text-cyan-400" />
            <span>Processing Web Corpus</span>
          </div>
          <p className="text-xs text-indigo-300/90 pl-6">
            {steps[indexingStep]}
          </p>
          <div className="w-full bg-slate-800 h-1.5 rounded-full mt-2.5 overflow-hidden">
            <div
              className="bg-gradient-to-r from-indigo-500 to-cyan-400 h-full transition-all duration-500 ease-out"
              style={{ width: `${((indexingStep + 1) / steps.length) * 100}%` }}
            />
          </div>
        </div>
      )}

      {/* Error message */}
      {indexError && (
        <div className="mt-4 p-3 rounded-xl border border-rose-500/30 bg-rose-950/30 text-rose-300 text-xs flex items-start gap-2.5">
          <AlertCircle className="w-4 h-4 text-rose-400 mt-0.5 shrink-0" />
          <div className="flex-1">
            <span className="font-semibold block mb-0.5">Indexing Failed</span>
            <p className="text-rose-200/90">{indexError}</p>
          </div>
        </div>
      )}

      {/* Success notification */}
      {indexSuccess && (
        <div className="mt-4 p-3 rounded-xl border border-emerald-500/30 bg-emerald-950/30 text-emerald-300 text-xs flex items-start gap-2.5">
          <CheckCircle2 className="w-4 h-4 text-emerald-400 mt-0.5 shrink-0" />
          <div>
            <span className="font-semibold block">Indexed Successfully!</span>
            <p className="text-emerald-200/90 mt-0.5">
              Extracted <span className="font-bold underline">{indexSuccess.total_chunks} chunks</span> into ChromaDB & TF-IDF matrix.
            </p>
          </div>
        </div>
      )}

      {/* Current Active Index Info */}
      {status && status.indexed && (
        <div className="mt-4 pt-4 border-t border-slate-800/80">
          <div className="flex items-center justify-between text-xs text-slate-400 mb-2 font-medium">
            <span className="flex items-center gap-1.5">
              <Layers className="w-3.5 h-3.5 text-cyan-400" /> Active Knowledge Source
            </span>
            <span className="px-2 py-0.5 rounded-full bg-emerald-500/10 border border-emerald-500/30 text-emerald-400 font-semibold text-[10px]">
              Ready for Queries
            </span>
          </div>

          <div className="p-3 rounded-xl bg-slate-950/70 border border-slate-800 space-y-2">
            <a
              href={status.indexed_url}
              target="_blank"
              rel="noopener noreferrer"
              className="text-xs font-mono text-cyan-300 hover:text-cyan-200 hover:underline flex items-center gap-1 truncate"
              title={status.indexed_url}
            >
              <span className="truncate">{status.indexed_url}</span>
              <ExternalLink className="w-3 h-3 shrink-0" />
            </a>

            <div className="grid grid-cols-2 gap-2 text-[11px] pt-1">
              <div className="bg-slate-900/80 p-2 rounded-lg border border-slate-800">
                <span className="text-slate-400 block text-[10px] uppercase tracking-wider">Total Chunks</span>
                <span className="font-bold text-slate-100 text-sm">{status.total_chunks}</span>
              </div>
              <div className="bg-slate-900/80 p-2 rounded-lg border border-slate-800">
                <span className="text-slate-400 block text-[10px] uppercase tracking-wider">Storage Engine</span>
                <span className="font-bold text-slate-100 text-sm">{status.vector_database || 'ChromaDB'}</span>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

