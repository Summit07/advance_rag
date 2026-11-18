'use client';

import React, { useState } from 'react';
import { Layers, Sparkles, Database, Search, Cpu, ChevronDown, ChevronUp, Zap } from 'lucide-react';

export default function PipelineExplainer() {
  const [isOpen, setIsOpen] = useState(false);

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/40 p-4 backdrop-blur-xl">
      <button
        onClick={() => setIsOpen(!isOpen)}
        className="w-full flex items-center justify-between text-left text-xs font-semibold text-slate-300 hover:text-white transition-colors"
      >
        <span className="flex items-center gap-2">
          <Layers className="w-4 h-4 text-cyan-400" />
          Advance RAG Pipeline + Jev Decision
        </span>
        {isOpen ? <ChevronUp className="w-4 h-4 text-slate-500" /> : <ChevronDown className="w-4 h-4 text-slate-500" />}
      </button>

      {isOpen && (
        <div className="mt-3 space-y-2.5 pt-2 border-t border-slate-800/80 text-[11px] text-slate-400 animate-fadeIn">
          <div className="flex items-start gap-2.5 p-2 rounded-lg bg-slate-950/60 border border-slate-800">
            <Sparkles className="w-4 h-4 text-indigo-400 shrink-0 mt-0.5" />
            <div>
              <span className="font-semibold text-slate-200 block">1. Multi-Query Expansion</span>
              Claude writes alternative search queries to capture varied vocabulary and boost candidate recall.
            </div>
          </div>

          <div className="flex items-start gap-2.5 p-2 rounded-lg bg-slate-950/60 border border-slate-800">
            <Database className="w-4 h-4 text-cyan-400 shrink-0 mt-0.5" />
            <div>
              <span className="font-semibold text-slate-200 block">2. Hybrid Retrieval (ChromaDB + TF-IDF)</span>
              65% Dense semantic vectors (MiniLM-L6-v2) + 35% Sparse keyword matching retrieve broad candidates.
            </div>
          </div>

          <div className="flex items-start gap-2.5 p-2 rounded-lg bg-slate-950/60 border border-slate-800">
            <Zap className="w-4 h-4 text-violet-400 shrink-0 mt-0.5" />
            <div>
              <span className="font-semibold text-slate-200 block">3. Jev Fast Decision Reranking (TypeSafe AI)</span>
              Evaluates evidence usefulness, filters out irrelevant noise (&lt; threshold), saving LLM tokens and time.
            </div>
          </div>

          <div className="flex items-start gap-2.5 p-2 rounded-lg bg-slate-950/60 border border-slate-800">
            <Cpu className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
            <div>
              <span className="font-semibold text-slate-200 block">4. Grounded Answer Synthesis</span>
              Claude receives only high-purity, Jev-verified chunks to generate accurate, hallucination-free answers.
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

