'use client';

import React from 'react';
import { Database, Globe, CheckCircle2, AlertTriangle, RefreshCw, Zap } from 'lucide-react';

export default function StatusBadge({ status, loading, onRefresh }) {
  const isOnline = status && status.connected !== false;
  const isIndexed = status && status.indexed;
  const jevEngine = status?.jev_engine || 'jev-active';

  return (
    <div className="flex flex-wrap items-center gap-2 text-xs">
      {/* Backend connection pill */}
      <div
        className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full border transition-all ${
          isOnline
            ? 'bg-emerald-950/40 border-emerald-500/30 text-emerald-300'
            : 'bg-rose-950/40 border-rose-500/30 text-rose-300'
        }`}
      >
        <span
          className={`w-2 h-2 rounded-full ${
            isOnline ? 'bg-emerald-400 animate-pulse' : 'bg-rose-400'
          }`}
        />
        <span className="font-medium">
          {isOnline ? 'FastAPI Online' : 'FastAPI Offline'}
        </span>
      </div>

      {/* ChromaDB Pill */}
      <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-full border bg-slate-900/70 border-slate-700/60 text-slate-300">
        <Database className="w-3 h-3 text-cyan-400" />
        <span>ChromaDB</span>
      </div>

      {/* Jev Decision Reranker Pill */}
      <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-full border bg-violet-950/40 border-violet-500/30 text-violet-300" title={`Jev Decision Reranker (${jevEngine})`}>
        <Zap className="w-3 h-3 text-violet-400" />
        <span className="font-medium">Jev Reranker</span>
      </div>

      {/* Active LLM Pill */}
      {status?.active_llm && status.active_llm !== 'none' && (
        <div
          className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full border ${
            status.active_llm === 'groq'
              ? 'bg-amber-950/40 border-amber-500/30 text-amber-300'
              : 'bg-indigo-950/40 border-indigo-500/30 text-indigo-300'
          }`}
          title={`Active LLM: ${status.active_llm.toUpperCase()} (${status.llm_model})`}
        >
          <span className="w-1.5 h-1.5 rounded-full bg-current" />
          <span className="font-medium">
            {status.active_llm === 'groq' ? '⚡ Groq (Primary)' : 'Claude'}
          </span>
        </div>
      )}

      {/* Indexed Status Pill */}
      <div
        className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full border transition-all ${
          isIndexed
            ? 'bg-indigo-950/40 border-indigo-500/30 text-indigo-300'
            : 'bg-amber-950/40 border-amber-500/30 text-amber-300'
        }`}
      >
        <Globe className="w-3 h-3" />
        {isIndexed ? (
          <span className="font-medium flex items-center gap-1">
            <CheckCircle2 className="w-3 h-3 text-indigo-400" />
            {status.total_chunks} Chunks Indexed
          </span>
        ) : (
          <span className="flex items-center gap-1">
            <AlertTriangle className="w-3 h-3 text-amber-400" />
            No Website Indexed
          </span>
        )}
      </div>

      {/* Manual refresh button */}
      <button
        onClick={onRefresh}
        disabled={loading}
        title="Check Backend Connection"
        className="p-1.5 rounded-lg border border-slate-700/60 bg-slate-900/60 hover:bg-slate-800 text-slate-400 hover:text-slate-200 transition-colors disabled:opacity-50"
      >
        <RefreshCw className={`w-3 h-3 ${loading ? 'animate-spin text-cyan-400' : ''}`} />
      </button>
    </div>
  );
}

