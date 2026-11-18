'use client';

import React, { useState, useEffect, useRef } from 'react';
import Navbar from '../components/Navbar';
import UrlIndexer from '../components/UrlIndexer';
import ChatMessage from '../components/ChatMessage';
import ChatInput from '../components/ChatInput';
import PipelineExplainer from '../components/PipelineExplainer';
import SettingsModal from '../components/SettingsModal';
import { fetchStatus, askQuestion } from '../lib/api';
import {
  Sparkles,
  Bot,
  Loader2,
  AlertCircle,
  HelpCircle,
  BookOpen,
  ArrowRight,
  Database,
  Search,
  RefreshCw,
} from 'lucide-react';

export default function Home() {
  const [status, setStatus] = useState(null);
  const [loadingStatus, setLoadingStatus] = useState(true);
  const [messages, setMessages] = useState([]);
  const [isQuerying, setIsQuerying] = useState(false);
  const [queryError, setQueryError] = useState(null);
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);

  const messagesEndRef = useRef(null);

  // Auto-scroll chat to bottom
  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isQuerying]);

  // Load backend status on mount
  const checkStatus = async () => {
    setLoadingStatus(true);
    try {
      const data = await fetchStatus();
      setStatus({ ...data, connected: true });
    } catch (err) {
      console.warn('Backend status check error:', err);
      setStatus({ connected: false, indexed: false, total_chunks: 0 });
    } finally {
      setLoadingStatus(false);
    }
  };

  useEffect(() => {
    checkStatus();
  }, []);

  const handleIndexSuccess = (indexResult) => {
    setStatus((prev) => ({
      ...prev,
      indexed: true,
      indexed_url: indexResult.url,
      total_chunks: indexResult.total_chunks,
      connected: true,
    }));

    // Add welcoming message
    setMessages((prev) => [
      ...prev,
      {
        id: Date.now().toString(),
        role: 'assistant',
        content: `Website successfully indexed! I have processed and indexed **${indexResult.total_chunks} chunks** from [${indexResult.url}](${indexResult.url}) into ChromaDB and TF-IDF. You can now ask questions about its content.`,
        expanded_queries: [],
        retrieved_documents: [],
        sources: [indexResult.url],
        timestamp: new Date().toLocaleTimeString(),
      },
    ]);
  };

  const handleSendMessage = async (questionText) => {
    if (!questionText.trim() || isQuerying) return;

    setQueryError(null);
    const userMessage = {
      id: Date.now().toString(),
      role: 'user',
      content: questionText,
      timestamp: new Date().toLocaleTimeString(),
    };

    setMessages((prev) => [...prev, userMessage]);
    setIsQuerying(true);

    try {
      const result = await askQuestion(questionText);
      const assistantMessage = {
        id: (Date.now() + 1).toString(),
        role: 'assistant',
        content: result.answer || 'No answer returned.',
        expanded_queries: result.expanded_queries || [],
        retrieved_documents: result.retrieved_documents || [],
        sources: result.sources || [],
        jev_decision: result.jev_decision || null,
        llm_provider: result.llm_provider || null,
        llm_model: result.llm_model || null,
        timestamp: new Date().toLocaleTimeString(),
      };
      setMessages((prev) => [...prev, assistantMessage]);
    } catch (err) {
      console.error('Error asking question:', err);
      setQueryError(err.message || 'Failed to get answer from backend');
      setMessages((prev) => [
        ...prev,
        {
          id: (Date.now() + 1).toString(),
          role: 'assistant',
          content: `⚠️ **Query Error**: ${err.message || 'An error occurred while communicating with the backend.'}\n\nPlease check your \`GROQ_API_KEY\` (primary) or \`ANTHROPIC_API_KEY\` (fallback) in \`backend/.env\` and make sure the FastAPI server is running.`,
          expanded_queries: [],
          retrieved_documents: [],
          sources: [],
          timestamp: new Date().toLocaleTimeString(),
        },
      ]);
    } finally {
      setIsQuerying(false);
    }
  };

  const handleClearChat = () => {
    setMessages([]);
    setQueryError(null);
  };

  const isIndexed = Boolean(status && status.indexed);

  return (
    <div className="min-h-screen flex flex-col bg-slate-950 text-slate-100">
      {/* Navigation & Status Header */}
      <Navbar
        status={status}
        loadingStatus={loadingStatus}
        onRefreshStatus={checkStatus}
        onOpenSettings={() => setIsSettingsOpen(true)}
      />

      {/* Main Workspace Layout */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-4 sm:p-6 lg:p-8 flex flex-col">
        {/* Backend Offline Alert Banner */}
        {status && !status.connected && !loadingStatus && (
          <div className="mb-5 p-4 rounded-2xl border border-rose-500/30 bg-rose-950/40 text-rose-200 text-xs flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 shadow-lg">
            <div className="flex items-start gap-3">
              <AlertCircle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5 sm:mt-0" />
              <div>
                <p className="font-semibold text-rose-100 text-sm">FastAPI Backend is Offline</p>
                <p className="text-rose-300/80 mt-1">
                  Run in terminal: <code className="bg-slate-950/80 px-2 py-0.5 rounded text-cyan-300 font-mono">cd backend && source venv/bin/activate && uvicorn main:app --reload --port 8000</code>
                </p>
              </div>
            </div>
            <button
              onClick={checkStatus}
              className="px-3.5 py-1.5 rounded-xl bg-rose-600/40 hover:bg-rose-600/60 border border-rose-500/40 text-rose-100 font-medium transition-colors shrink-0 flex items-center gap-1.5 cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span>Retry Connection</span>
            </button>
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 flex-1 items-start">
          {/* Left Column: Indexing Hub & Knowledge Base (lg:col-span-4) */}
          <div className="lg:col-span-4 space-y-5">
            <UrlIndexer
              status={status}
              onIndexSuccess={handleIndexSuccess}
              backendOnline={status?.connected}
            />

            <PipelineExplainer />

            {/* Quick Testing Tips */}
            <div className="p-4 rounded-2xl border border-slate-800/80 bg-slate-900/30 text-xs text-slate-400 space-y-2">
              <span className="font-semibold text-slate-300 flex items-center gap-1.5">
                <HelpCircle className="w-3.5 h-3.5 text-cyan-400" />
                Quick Steps
              </span>
              <p className="leading-relaxed">
                1. Pick a preset or enter any public URL and click <strong>Index Webpage</strong>.
              </p>
              <p className="leading-relaxed">
                2. Once indexed, type your question in the chat on the right.
              </p>
              <p className="leading-relaxed">
                3. Inspect <strong>Query Expansions</strong> and <strong>Retrieved Chunks</strong> to verify the hybrid search scores.
              </p>
            </div>
          </div>

          {/* Right Column: Interactive Chat & Retrieval Arena (lg:col-span-8) */}
          <div className="lg:col-span-8 flex flex-col h-[calc(100vh-8rem)] rounded-2xl border border-slate-800 bg-slate-900/30 backdrop-blur-xl overflow-hidden shadow-2xl">
            {/* Chat Messages Scroll Container */}
            <div className="flex-1 overflow-y-auto p-4 sm:p-6 space-y-4">
              {messages.length === 0 ? (
                /* Empty State Screen */
                <div className="h-full flex flex-col items-center justify-center text-center p-6 max-w-md mx-auto space-y-4 my-auto">
                  <div className="w-16 h-16 rounded-2xl bg-gradient-to-tr from-indigo-500/20 via-cyan-500/20 to-emerald-500/20 border border-slate-800 flex items-center justify-center shadow-inner">
                    <Bot className="w-8 h-8 text-cyan-400" />
                  </div>

                  <div>
                    <h3 className="text-lg font-bold text-slate-100">
                      Advance RAG Chat Arena
                    </h3>
                    <p className="text-xs text-slate-400 mt-1.5 leading-relaxed">
                      {isIndexed
                        ? `The index is ready with ${status.total_chunks} chunks. Ask any question to retrieve answers grounded in the website content.`
                        : 'Enter a website URL on the left panel to begin. Once indexed, the RAG engine will use Hybrid Search (ChromaDB + TF-IDF) and Claude to answer your queries.'}
                    </p>
                  </div>

                  {isIndexed && (
                    <div className="w-full space-y-2 pt-2">
                      <span className="text-[11px] text-slate-500 uppercase tracking-wider font-semibold block">
                        Try asking:
                      </span>
                      {[
                        'What are the core topics covered on this page?',
                        'Summarize the key takeaways in 3 bullet points',
                        'Explain the main concepts in simple terms',
                      ].map((prompt, idx) => (
                        <button
                          key={idx}
                          onClick={() => handleSendMessage(prompt)}
                          className="w-full p-2.5 rounded-xl border border-slate-800 bg-slate-900/80 hover:bg-slate-800 hover:border-slate-700 text-xs text-slate-300 hover:text-white transition-all text-left flex items-center justify-between group cursor-pointer"
                        >
                          <span>{prompt}</span>
                          <ArrowRight className="w-3.5 h-3.5 text-slate-500 group-hover:text-cyan-400 group-hover:translate-x-0.5 transition-all" />
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              ) : (
                /* Chat Messages History */
                <>
                  {messages.map((msg) => (
                    <ChatMessage key={msg.id} message={msg} />
                  ))}

                  {/* Loading Thinking Indicator */}
                  {isQuerying && (
                    <div className="flex justify-start gap-3 max-w-4xl mx-auto my-4 px-2 animate-fadeIn">
                      <div className="w-8 h-8 rounded-full bg-gradient-to-tr from-cyan-600 to-indigo-600 p-[1px] shrink-0">
                        <div className="w-full h-full bg-slate-950 rounded-full flex items-center justify-center text-cyan-300">
                          <Bot className="w-4 h-4" />
                        </div>
                      </div>

                      <div className="rounded-2xl rounded-tl-sm border border-slate-800 bg-slate-900/60 p-4 shadow-lg space-y-2">
                        <div className="flex items-center gap-2 text-xs font-medium text-cyan-300">
                          <Loader2 className="w-3.5 h-3.5 animate-spin text-cyan-400" />
                          <span>Executing Advance RAG Pipeline...</span>
                        </div>
                        <p className="text-[11px] text-slate-400">
                          Expanding queries with Claude • ChromaDB vector search • TF-IDF keyword scoring • Grounding answer
                        </p>
                      </div>
                    </div>
                  )}

                  <div ref={messagesEndRef} />
                </>
              )}
            </div>

            {/* Bottom Chat Input Bar */}
            <div className="border-t border-slate-800/80 bg-slate-950/60 pt-3">
              <ChatInput
                onSendMessage={handleSendMessage}
                isLoading={isQuerying}
                isIndexed={isIndexed}
                onClearChat={handleClearChat}
                hasMessages={messages.length > 0}
              />
            </div>
          </div>
        </div>
      </main>

      {/* Settings Modal */}
      <SettingsModal
        isOpen={isSettingsOpen}
        onClose={() => setIsSettingsOpen(false)}
        onSave={() => checkStatus()}
      />
    </div>
  );
}
