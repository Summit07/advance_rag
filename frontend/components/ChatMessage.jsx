'use client';

import React, { useState } from 'react';
import {
  User,
  Bot,
  Copy,
  Check,
  ChevronDown,
  ChevronUp,
  Search,
  FileText,
  ExternalLink,
  Sparkles,
  BarChart2,
  Quote,
  Zap,
  Filter,
} from 'lucide-react';

export default function ChatMessage({ message }) {
  const isUser = message.role === 'user';
  const [copied, setCopied] = useState(false);
  const [showQueries, setShowQueries] = useState(false);
  const [showChunks, setShowChunks] = useState(false);
  const [showJev, setShowJev] = useState(false);
  const [expandedChunkIndex, setExpandedChunkIndex] = useState(null);

  const handleCopy = () => {
    if (!message.content) return;
    navigator.clipboard.writeText(message.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const toggleChunk = (idx) => {
    setExpandedChunkIndex(expandedChunkIndex === idx ? null : idx);
  };

  if (isUser) {
    return (
      <div className="flex justify-end gap-3 max-w-4xl mx-auto my-3 px-2">
        <div className="flex flex-col items-end max-w-2xl">
          <div className="rounded-2xl rounded-tr-sm bg-gradient-to-r from-indigo-600 to-indigo-700 px-4 py-3 text-white text-sm shadow-md shadow-indigo-900/20 leading-relaxed break-words">
            {message.content}
          </div>
          <span className="text-[10px] text-slate-400 mt-1 mr-1">You</span>
        </div>
        <div className="w-8 h-8 rounded-full bg-slate-800 border border-slate-700 flex items-center justify-center text-slate-300 shrink-0">
          <User className="w-4 h-4" />
        </div>
      </div>
    );
  }

  // Assistant message
  const hasExpandedQueries = message.expanded_queries && message.expanded_queries.length > 0;
  const hasChunks = message.retrieved_documents && message.retrieved_documents.length > 0;
  const hasSources = message.sources && message.sources.length > 0;

  return (
    <div className="flex justify-start gap-3 max-w-4xl mx-auto my-4 px-2">
      <div className="w-8 h-8 rounded-full bg-gradient-to-tr from-cyan-600 to-indigo-600 p-[1px] shrink-0 shadow-md shadow-cyan-600/20">
        <div className="w-full h-full bg-slate-950 rounded-full flex items-center justify-center text-cyan-300">
          <Bot className="w-4 h-4" />
        </div>
      </div>

      <div className="flex-1 max-w-3xl space-y-3">
        {/* Main Answer Card */}
        <div className="rounded-2xl rounded-tl-sm border border-slate-800 bg-slate-900/60 p-4 text-slate-100 text-sm shadow-lg backdrop-blur-md">
          {/* Answer Header */}
          <div className="flex items-center justify-between pb-2 mb-2 border-b border-slate-800/80">
            <div className="flex items-center gap-2">
              <span className="text-xs font-semibold text-slate-400 flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 text-cyan-400" />
                Advance RAG Response
              </span>
              {message.llm_provider && (
                <span
                  className={`text-[10px] font-mono px-2 py-0.5 rounded-full border ${
                    message.llm_provider === 'groq'
                      ? 'bg-amber-500/10 border-amber-500/30 text-amber-300'
                      : 'bg-indigo-500/10 border-indigo-500/30 text-indigo-300'
                  }`}
                  title={message.llm_model}
                >
                  {message.llm_provider === 'groq' ? '⚡ Groq' : 'Claude'} ({message.llm_model})
                </span>
              )}
            </div>
            <button
              onClick={handleCopy}
              className="flex items-center gap-1 text-[11px] text-slate-400 hover:text-slate-200 transition-colors px-2 py-0.5 rounded-md hover:bg-slate-800"
              title="Copy answer"
            >
              {copied ? (
                <>
                  <Check className="w-3 h-3 text-emerald-400" />
                  <span className="text-emerald-400">Copied</span>
                </>
              ) : (
                <>
                  <Copy className="w-3 h-3" />
                  <span>Copy</span>
                </>
              )}
            </button>
          </div>

          {/* Answer Text */}
          <div className="prose prose-invert prose-sm max-w-none whitespace-pre-wrap leading-relaxed text-slate-200">
            {message.content}
          </div>

          {/* Sources Footnote */}
          {hasSources && (
            <div className="mt-3 pt-3 border-t border-slate-800/60 flex flex-wrap items-center gap-1.5 text-xs">
              <span className="text-slate-400 text-[11px] font-medium mr-1">Sources:</span>
              {message.sources.map((src, i) => (
                <a
                  key={i}
                  href={src}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-slate-800/80 hover:bg-slate-800 border border-slate-700/60 text-cyan-300 hover:text-cyan-200 text-[11px] transition-colors truncate max-w-xs"
                >
                  <span className="truncate">{src}</span>
                  <ExternalLink className="w-2.5 h-2.5 shrink-0" />
                </a>
              ))}
            </div>
          )}
        </div>

        {/* Interactive Advanced RAG Telemetry Controls */}
        <div className="flex flex-wrap items-center gap-2 pl-1">
          {/* Query Expansion Toggle */}
          {hasExpandedQueries && (
            <button
              onClick={() => setShowQueries(!showQueries)}
              className={`flex items-center gap-1.5 px-3 py-1 rounded-lg text-xs font-medium border transition-all ${
                showQueries
                  ? 'bg-indigo-950/60 border-indigo-500/40 text-indigo-300'
                  : 'bg-slate-900/60 border-slate-800 text-slate-400 hover:text-slate-200 hover:bg-slate-800'
              }`}
            >
              <Search className="w-3 h-3 text-indigo-400" />
              <span>Query Expansions ({message.expanded_queries.length})</span>
              {showQueries ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
            </button>
          )}

          {/* Retrieved Chunks Toggle */}
          {hasChunks && (
            <button
              onClick={() => setShowChunks(!showChunks)}
              className={`flex items-center gap-1.5 px-3 py-1 rounded-lg text-xs font-medium border transition-all ${
                showChunks
                  ? 'bg-cyan-950/60 border-cyan-500/40 text-cyan-300'
                  : 'bg-slate-900/60 border-slate-800 text-slate-400 hover:text-slate-200 hover:bg-slate-800'
              }`}
            >
              <BarChart2 className="w-3 h-3 text-cyan-400" />
              <span>Retrieved Chunks & Scores ({message.retrieved_documents.length})</span>
              {showChunks ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
            </button>
          )}

          {/* Jev Decision Toggle */}
          {message.jev_decision && (
            <button
              onClick={() => setShowJev(!showJev)}
              className={`flex items-center gap-1.5 px-3 py-1 rounded-lg text-xs font-medium border transition-all ${
                showJev
                  ? 'bg-violet-950/60 border-violet-500/40 text-violet-300'
                  : 'bg-slate-900/60 border-slate-800 text-slate-400 hover:text-slate-200 hover:bg-slate-800'
              }`}
            >
              <Zap className="w-3 h-3 text-violet-400" />
              <span>Jev Reranker ({message.jev_decision.selected_count}/{message.jev_decision.candidate_count})</span>
              {showJev ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
            </button>
          )}
        </div>

        {/* Collapsible Jev Decision Drawer */}
        {showJev && message.jev_decision && (
          <div className="p-3.5 rounded-xl border border-violet-500/20 bg-violet-950/20 space-y-2 animate-fadeIn text-xs">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-violet-300 font-semibold">
                <Zap className="w-3.5 h-3.5 text-violet-400" />
                <span>Jev Fast Decision Reranking (TypeSafe AI)</span>
              </div>
              <span className="text-[10px] text-violet-300 font-mono px-2 py-0.5 rounded-full bg-violet-500/10 border border-violet-500/20">
                {message.jev_decision.engine}
              </span>
            </div>
            <p className="text-[11px] text-slate-400">
              Evaluated evidence usefulness across <strong>{message.jev_decision.candidate_count} candidate chunks</strong>, dropped <strong>{message.jev_decision.filtered_out_count} noise chunks</strong> (&lt; {message.jev_decision.threshold} cutoff), and passed <strong>{message.jev_decision.selected_count} high-confidence chunks</strong> to Claude.
            </p>
            {message.jev_decision.tokens_saved_estimate > 0 && (
              <div className="flex items-center gap-2 pt-1 text-[11px] text-emerald-400 font-medium">
                <span className="w-2 h-2 rounded-full bg-emerald-400" />
                <span>Saved ~{message.jev_decision.tokens_saved_estimate} prompt tokens, reducing LLM latency and API cost.</span>
              </div>
            )}
          </div>
        )}

        {/* Collapsible Expanded Queries Drawer */}
        {showQueries && hasExpandedQueries && (
          <div className="p-3.5 rounded-xl border border-indigo-500/20 bg-indigo-950/20 space-y-2 animate-fadeIn text-xs">
            <div className="flex items-center gap-2 text-indigo-300 font-semibold mb-1">
              <Search className="w-3.5 h-3.5" />
              <span>Generated Query Expansions (Claude Multi-Query)</span>
            </div>
            <p className="text-[11px] text-slate-400 mb-2">
              The model rephrased your question to capture synonymy and boost hybrid retrieval recall:
            </p>
            <div className="space-y-1.5">
              {message.expanded_queries.map((q, idx) => (
                <div
                  key={idx}
                  className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-slate-900/80 border border-slate-800 text-slate-200 font-mono text-xs"
                >
                  <span className="w-4 h-4 rounded-full bg-indigo-500/20 text-indigo-400 flex items-center justify-center text-[10px] shrink-0 font-bold">
                    {idx + 1}
                  </span>
                  <span className="truncate">{q}</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Collapsible Retrieved Chunks & Scores Drawer */}
        {showChunks && hasChunks && (
          <div className="p-3.5 rounded-xl border border-cyan-500/20 bg-cyan-950/20 space-y-3 animate-fadeIn text-xs">
            <div className="flex items-center justify-between mb-1">
              <div className="flex items-center gap-2 text-cyan-300 font-semibold">
                <BarChart2 className="w-3.5 h-3.5" />
                <span>Hybrid Retrieved Documents (Dense ChromaDB + TF-IDF)</span>
              </div>
              <span className="text-[10px] text-slate-400 font-mono">
                Formula: 0.65×Semantic + 0.35×Keyword
              </span>
            </div>

            <div className="space-y-2">
              {message.retrieved_documents.map((doc, idx) => {
                const scorePercent = Math.min(Math.round((doc.score || 0) * 100), 100);
                const isExpanded = expandedChunkIndex === idx;

                return (
                  <div
                    key={idx}
                    className="p-3 rounded-xl bg-slate-900/90 border border-slate-800 hover:border-slate-700 transition-all space-y-2"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span className="px-2 py-0.5 rounded bg-cyan-500/10 border border-cyan-500/30 text-cyan-400 font-mono font-bold text-[10px]">
                          Chunk #{idx + 1}
                        </span>
                        <span className="text-[11px] text-slate-400 font-medium">
                          Relevance:
                        </span>
                        <span className="font-mono font-semibold text-slate-200 text-xs">
                          {scorePercent}%
                        </span>
                      </div>

                      {/* Score Bar */}
                      <div className="w-24 bg-slate-800 h-2 rounded-full overflow-hidden shrink-0">
                        <div
                          className={`h-full rounded-full transition-all ${
                            scorePercent > 65
                              ? 'bg-emerald-400'
                              : scorePercent > 35
                              ? 'bg-cyan-400'
                              : 'bg-amber-400'
                          }`}
                          style={{ width: `${scorePercent}%` }}
                        />
                      </div>
                    </div>

                    {/* Chunk text snippet */}
                    <div className="relative">
                      <p
                        className={`text-slate-300 text-xs font-serif leading-relaxed italic bg-slate-950/60 p-2.5 rounded-lg border border-slate-800/80 ${
                          !isExpanded ? 'line-clamp-3' : ''
                        }`}
                      >
                        <Quote className="w-3 h-3 inline-block mr-1 text-slate-500 -mt-1" />
                        {doc.text}
                      </p>
                      <button
                        onClick={() => toggleChunk(idx)}
                        className="mt-1 text-[10px] text-cyan-400 hover:text-cyan-300 font-semibold flex items-center gap-0.5"
                      >
                        {isExpanded ? 'Show less' : 'Read full chunk'}
                      </button>
                    </div>

                    {/* Document Source */}
                    {doc.source && (
                      <div className="text-[10px] text-slate-400 truncate flex items-center gap-1 pt-1 border-t border-slate-800/50">
                        <span className="text-slate-500">Source:</span>
                        <a
                          href={doc.source}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="hover:text-cyan-300 hover:underline truncate"
                        >
                          {doc.source}
                        </a>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

