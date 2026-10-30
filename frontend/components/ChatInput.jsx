'use client';

import React, { useState, useRef, useEffect } from 'react';
import { Send, Sparkles, Trash2, StopCircle, CornerDownLeft, AlertCircle } from 'lucide-react';

const SUGGESTIONS = [
  'Summarize the key concepts of this page',
  'What are the main technical takeaways?',
  'Explain the methodology described here',
  'List 3 important points with bullet points',
];

export default function ChatInput({
  onSendMessage,
  isLoading,
  isIndexed,
  onClearChat,
  hasMessages,
}) {
  const [input, setInput] = useState('');
  const textareaRef = useRef(null);

  const handleSubmit = (e) => {
    if (e) e.preventDefault();
    if (!input.trim() || isLoading || !isIndexed) return;
    onSendMessage(input.trim());
    setInput('');
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  const handleSelectSuggestion = (suggestion) => {
    if (!isIndexed || isLoading) return;
    setInput(suggestion);
    if (textareaRef.current) {
      textareaRef.current.focus();
    }
  };

  const handleInputChange = (e) => {
    setInput(e.target.value);
    // Auto-grow height
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 160)}px`;
    }
  };

  return (
    <div className="w-full max-w-4xl mx-auto px-4 pb-4">
      {/* Quick Suggestion Chips */}
      {isIndexed && !isLoading && (
        <div className="flex flex-wrap items-center gap-1.5 mb-2.5">
          <span className="text-[11px] text-slate-400 font-medium mr-1 flex items-center gap-1">
            <Sparkles className="w-3 h-3 text-cyan-400" /> Prompts:
          </span>
          {SUGGESTIONS.map((suggestion, idx) => (
            <button
              key={idx}
              type="button"
              onClick={() => handleSelectSuggestion(suggestion)}
              className="text-xs px-2.5 py-1 rounded-lg border border-slate-800 bg-slate-900/60 hover:bg-slate-800 hover:border-slate-700 text-slate-300 hover:text-white transition-all text-left"
            >
              {suggestion}
            </button>
          ))}
        </div>
      )}

      {/* Input container */}
      <div className="relative rounded-2xl border border-slate-700/80 bg-slate-900/80 backdrop-blur-xl shadow-2xl p-2 focus-within:border-indigo-500/80 focus-within:ring-2 focus-within:ring-indigo-500/20 transition-all">
        {!isIndexed && (
          <div className="mb-2 p-2 rounded-xl bg-amber-950/30 border border-amber-500/30 text-amber-300 text-xs flex items-center gap-2">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>Please index a website first using the panel on the left before submitting questions.</span>
          </div>
        )}

        <form onSubmit={handleSubmit} className="flex items-end gap-2">
          <textarea
            ref={textareaRef}
            rows={1}
            value={input}
            onChange={handleInputChange}
            onKeyDown={handleKeyDown}
            disabled={isLoading || !isIndexed}
            placeholder={
              isIndexed
                ? 'Ask anything about the indexed website... (Shift+Enter for newline)'
                : 'Index a website first to ask questions...'
            }
            className="w-full resize-none bg-transparent px-3 py-2 text-sm text-slate-100 placeholder-slate-500 focus:outline-none disabled:opacity-50 max-h-40 leading-relaxed"
          />

          <div className="flex items-center gap-1.5 shrink-0 mb-1">
            {hasMessages && (
              <button
                type="button"
                onClick={onClearChat}
                disabled={isLoading}
                title="Clear conversation"
                className="p-2 rounded-xl border border-slate-800 bg-slate-800/40 hover:bg-slate-800 text-slate-400 hover:text-rose-400 transition-colors disabled:opacity-50"
              >
                <Trash2 className="w-4 h-4" />
              </button>
            )}

            <button
              type="submit"
              disabled={isLoading || !input.trim() || !isIndexed}
              className="flex items-center justify-center p-2.5 rounded-xl bg-gradient-to-r from-indigo-600 to-cyan-500 hover:from-indigo-500 hover:to-cyan-400 active:scale-95 text-white disabled:opacity-40 disabled:pointer-events-none transition-all shadow-md shadow-indigo-600/30 cursor-pointer"
            >
              <Send className="w-4 h-4" />
            </button>
          </div>
        </form>

        <div className="flex items-center justify-between px-2 pt-1.5 text-[10px] text-slate-400 border-t border-slate-800/60 mt-1">
          <span>Press Enter to send</span>
          <span className={`${input.length > 950 ? 'text-amber-400 font-bold' : ''}`}>
            {input.length}/1000
          </span>
        </div>
      </div>
    </div>
  );
}

