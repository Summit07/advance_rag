'use client';

import React from 'react';
import { Sparkles, Sliders, Layers, Github } from 'lucide-react';
import StatusBadge from './StatusBadge';

export default function Navbar({ status, loadingStatus, onRefreshStatus, onOpenSettings }) {
  return (
    <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-slate-950/80 backdrop-blur-md">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-4">
        {/* Brand identity */}
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-indigo-600 via-cyan-500 to-emerald-400 p-[1.5px] shadow-lg shadow-indigo-500/20">
            <div className="w-full h-full bg-slate-950 rounded-[10px] flex items-center justify-center">
              <Sparkles className="w-5 h-5 text-cyan-400 animate-pulse" />
            </div>
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="font-extrabold text-lg tracking-tight bg-gradient-to-r from-white via-slate-100 to-slate-400 bg-clip-text text-transparent">
                Advance RAG
              </span>
              <span className="text-[10px] font-semibold tracking-wider uppercase px-2 py-0.5 rounded-full bg-indigo-500/10 border border-indigo-500/30 text-indigo-400">
                Hybrid AI
              </span>
            </div>
            <p className="text-[11px] text-slate-400 font-medium hidden sm:block">
              Multi-Query • ChromaDB + TF-IDF • Jev Reranking • Groq (Primary) / Claude (Fallback)
            </p>
          </div>
        </div>

        {/* Right side controls & Status */}
        <div className="flex items-center gap-3">
          <StatusBadge
            status={status}
            loading={loadingStatus}
            onRefresh={onRefreshStatus}
          />

          <button
            onClick={onOpenSettings}
            title="Configure Backend API"
            className="p-2 rounded-lg border border-slate-800 bg-slate-900/60 hover:bg-slate-800 hover:border-slate-700 text-slate-300 hover:text-white transition-all shadow-sm"
          >
            <Sliders className="w-4 h-4" />
          </button>
        </div>
      </div>
    </header>
  );
}

