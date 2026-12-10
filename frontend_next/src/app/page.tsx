"use client";

import React, { useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { marked } from "marked";
import {
  BarChart3,
  BookOpen,
  Compass,
  Database,
  Download,
  FileSpreadsheet,
  FileText,
  Globe,
  Layers,
  Network,
  Paperclip,
  RefreshCw,
  RotateCcw,
  Search,
  ShieldCheck,
  Sparkles,
  Trash2,
} from "lucide-react";
import HeroBlendShowcase from "@/components/HeroBlendShowcase";
import ThinkingPipeline from "@/components/ThinkingPipeline";
import ChartsPanel, { ChartSpec } from "@/components/ChartsPanel";
import KnowledgeGraph, { GraphData } from "@/components/KnowledgeGraph";

const SAMPLE_QUERIES = [
  "Global enterprise AI adoption and inference cost trends 2025",
  "Clinical efficacy and market outlook of GLP-1 therapies",
  "Grid-scale battery storage economics and deployment",
];

async function downloadDocx(endpoint: string, filename: string, payload: unknown) {
  const res = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Download failed (${res.status})`);
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export default function HomePage() {
  const [query, setQuery] = useState("");
  const [activeQuery, setActiveQuery] = useState("");
  const [threadId, setThreadId] = useState<string | null>(null);
  const [thinkingStep, setThinkingStep] = useState<number>(0);
  const [thoughts, setThoughts] = useState<string[]>([]);
  const [errorMsg, setErrorMsg] = useState("");

  const [uploadedFiles, setUploadedFiles] = useState<string[]>([]);
  const [uploading, setUploading] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [report, setReport] = useState("");
  const [routeUsed, setRouteUsed] = useState("");
  const [sources, setSources] = useState<string[]>([]);

  const [analyticsOpen, setAnalyticsOpen] = useState(false);
  const [analyticsLoading, setAnalyticsLoading] = useState(false);
  const [metrics, setMetrics] = useState<string[]>([]);
  const [charts, setCharts] = useState<ChartSpec[]>([]);
  const [graphData, setGraphData] = useState<GraphData | null>(null);
  const [analyticsPage, setAnalyticsPage] = useState(1);
  const [hasMore, setHasMore] = useState(false);

  const isResearching = thinkingStep >= 1 && thinkingStep <= 4;
  const hasSessionStarted = thinkingStep > 0 || Boolean(report);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files || []);
    if (!files.length) return;
    setUploading(true);
    setErrorMsg("");
    try {
      const formData = new FormData();
      files.forEach((f) => formData.append("files", f));
      const res = await fetch("/api/upload", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      setUploadedFiles((prev) => [...prev, ...files.map((f) => f.name)]);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleClearDocs = async () => {
    try {
      await fetch("/api/upload", { method: "DELETE" });
      setUploadedFiles([]);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to clear documents");
    }
  };

  const runResearch = async (overrideQuery?: string) => {
    const q = (overrideQuery ?? query).trim();
    if (!q || isResearching) return;

    setQuery(q);
    setActiveQuery(q);
    setErrorMsg("");
    setReport("");
    setRouteUsed("");
    setSources([]);
    setAnalyticsOpen(false);
    setMetrics([]);
    setCharts([]);
    setGraphData(null);

    setThinkingStep(1);
    setThoughts([`Evaluating query scope for "${q.slice(0, 70)}${q.length > 70 ? "..." : ""}"`]);

    const t1 = setTimeout(() => {
      setThinkingStep(2);
      setThoughts((prev) => [
        ...prev,
        uploadedFiles.length > 0
          ? `Searching ${uploadedFiles.length} uploaded document(s) and web sources...`
          : "Searching web sources for primary evidence...",
      ]);
    }, 850);

    const t2 = setTimeout(() => {
      setThinkingStep(3);
      setThoughts((prev) => [
        ...prev,
        "Cross-referencing extracted findings and verifying citations...",
      ]);
    }, 2200);

    const t3 = setTimeout(() => {
      setThinkingStep(4);
      setThoughts((prev) => [
        ...prev,
        "Writing structured summary, key findings, and recommendations...",
      ]);
    }, 3600);

    try {
      const payload: { query: string; thread_id?: string } = { query: q };
      if (threadId) payload.thread_id = threadId;

      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);

      clearTimeout(t1);
      clearTimeout(t2);
      clearTimeout(t3);

      setThinkingStep(5);
      setRouteUsed(data.route || "");
      setThreadId(data.thread_id || null);
      setReport(data.report || "");
      setSources(data.sources || []);
      setThoughts((prev) => [
        ...prev,
        `Synthesis complete with ${(data.sources || []).length} verified source(s).`,
      ]);
    } catch (err: unknown) {
      clearTimeout(t1);
      clearTimeout(t2);
      clearTimeout(t3);
      setThinkingStep(0);
      setErrorMsg(err instanceof Error ? err.message : "Research request failed");
    }
  };

  const runAnalytics = async () => {
    if (!activeQuery || !report) return;
    setAnalyticsLoading(true);
    setErrorMsg("");
    try {
      const res = await fetch("/api/analytics", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: activeQuery, report, sources }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Analytics failed");
      setMetrics(data.metrics || []);
      setCharts(data.charts || []);
      setGraphData(data.graph_data || null);
      setAnalyticsPage(1);
      setHasMore(Boolean(data.has_more));
      setAnalyticsOpen(true);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : "Analytics failed");
    } finally {
      setAnalyticsLoading(false);
    }
  };

  const loadMoreAnalytics = async () => {
    if (!activeQuery || analyticsLoading) return;
    setAnalyticsLoading(true);
    try {
      const res = await fetch("/api/analytics/more", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: activeQuery,
          report,
          sources,
          metrics,
          charts,
          graph_data: graphData,
          page: analyticsPage,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to load more analytics");
      setMetrics((prev) => [...prev, ...(data.metrics || [])]);
      setCharts((prev) => [...prev, ...(data.charts || [])]);
      if (data.graph_data?.nodes?.length) {
        setGraphData((prev) => ({
          nodes: [...(prev?.nodes || []), ...data.graph_data.nodes],
          edges: [...(prev?.edges || []), ...(data.graph_data.edges || [])],
        }));
      }
      setAnalyticsPage(data.page || analyticsPage + 1);
      setHasMore(Boolean(data.has_more));
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load more analytics");
    } finally {
      setAnalyticsLoading(false);
    }
  };

  const resetSession = () => {
    setQuery("");
    setActiveQuery("");
    setThreadId(null);
    setThinkingStep(0);
    setThoughts([]);
    setErrorMsg("");
    setReport("");
    setRouteUsed("");
    setSources([]);
    setAnalyticsOpen(false);
    setMetrics([]);
    setCharts([]);
    setGraphData(null);
    setAnalyticsPage(1);
    setHasMore(false);
  };

  const downloadPayload = {
    query: activeQuery,
    report,
    metrics,
    charts,
    graph_data: graphData,
    sources,
  };

  return (
    <div className="relative min-h-screen text-cocoa-ink">
      {/* Complete Bright Research + Nature Background + Layered Active Research & Analytics Reveals */}
      <div className="pointer-events-none fixed inset-0 z-0">
        <img
          src="/images/nature-research-bg.jpg"
          alt="Sunlit coastal research conservatory"
          className="h-full w-full object-cover"
        />
        <motion.img
          src="/images/research-active-bg.jpg"
          alt="Focused research workspace"
          initial={false}
          animate={{ opacity: hasSessionStarted && !analyticsOpen && !analyticsLoading ? 1 : 0 }}
          transition={{ duration: 0.75, ease: [0.22, 1, 0.36, 1] }}
          className="absolute inset-0 h-full w-full object-cover"
        />
        <motion.img
          src="/images/analytics-active-bg.jpg"
          alt="Coastal observatory analytics workspace"
          initial={false}
          animate={{ opacity: analyticsOpen || analyticsLoading ? 1 : 0 }}
          transition={{ duration: 0.75, ease: [0.22, 1, 0.36, 1] }}
          className="absolute inset-0 h-full w-full object-cover"
        />
        <div
          className="absolute inset-0 transition-opacity duration-700"
          style={{
            background:
              analyticsOpen || analyticsLoading
                ? "linear-gradient(180deg, rgba(16,101,127,0.88) 0%, rgba(22,134,168,0.68) 38%, rgba(255,255,255,0.22) 72%, rgba(139,90,60,0.10) 100%)"
                : hasSessionStarted
                ? "linear-gradient(180deg, rgba(16,101,127,0.88) 0%, rgba(22,134,168,0.68) 38%, rgba(255,255,255,0.22) 72%, rgba(139,90,60,0.12) 100%)"
                : "linear-gradient(180deg, rgba(16,101,127,0.90) 0%, rgba(22,134,168,0.72) 42%, rgba(255,255,255,0.18) 76%, rgba(255,255,255,0.18) 100%)",
          }}
        />
      </div>

      {/* Coastal Teal Frosted Header */}
      <header className="sticky top-0 z-30 border-b border-white/15 bg-[#10657F]/85 backdrop-blur-xl">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-5 py-3.5">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-white/25 bg-white/15 text-white shadow-sm">
              <Compass className="h-5 w-5" />
            </div>
            <span className="font-serif text-xl font-semibold tracking-tight text-white">
              D Tuning
            </span>
          </div>

          {!hasSessionStarted && (
            <div className="hidden items-center gap-6 text-xs font-medium text-white/85 md:flex">
              <a href="#workspace" className="transition hover:text-white">
                Workspace
              </a>
              <a href="#workflow" className="transition hover:text-white">
                Workflow
              </a>
              <a href="#capabilities" className="transition hover:text-white">
                Capabilities
              </a>
              <a href="#deliverables" className="transition hover:text-white">
                Deliverables
              </a>
            </div>
          )}

          <div className="flex items-center gap-2.5">
            <div className="inline-flex items-center gap-2 rounded-full border border-white/25 bg-white/15 px-3 py-1 font-mono text-xs text-white">
              <span
                className={`h-2 w-2 rounded-full ${
                  isResearching
                    ? "animate-pulse bg-crimson"
                    : thinkingStep === 5
                    ? "bg-[#7DD3E8]"
                    : "bg-white/80"
                }`}
              />
              {isResearching ? "Researching..." : thinkingStep === 5 ? "Complete" : "Ready"}
            </div>
            {report && (
              <button
                type="button"
                onClick={resetSession}
                className="inline-flex items-center gap-1.5 rounded-xl border border-white/25 bg-white/15 px-3 py-1.5 text-xs font-medium text-white hover:bg-crimson hover:border-crimson"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                New Research
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main id="workspace" className="relative z-10 mx-auto max-w-6xl space-y-10 px-5 py-10">
        <HeroBlendShowcase />

        {/* Research Query & Document Bar */}
        <section className="glass-card mb-6 p-6">
          <form
            className="flex flex-col gap-3 sm:flex-row"
            onSubmit={(e) => {
              e.preventDefault();
              runResearch();
            }}
          >
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Ask a research question or analyze uploaded documents..."
              className="flex-1 rounded-2xl border border-cocoa/25 bg-white/90 px-4 py-3.5 text-sm text-cocoa-ink placeholder:text-cocoa/50 focus:border-coastal focus:outline-none"
            />
            <button
              type="submit"
              disabled={isResearching || !query.trim()}
              className="inline-flex items-center justify-center gap-2 rounded-2xl bg-coastal px-6 py-3.5 text-sm font-semibold text-white shadow-sm transition hover:bg-coastal-dark disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Search className="h-4 w-4" />
              {isResearching ? "Researching..." : "Run Research"}
            </button>
          </form>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-cocoa/15 pt-4">
            <div className="flex flex-wrap gap-2">
              {SAMPLE_QUERIES.map((sq) => (
                <button
                  key={sq}
                  type="button"
                  onClick={() => runResearch(sq)}
                  className="rounded-full border border-cocoa/20 bg-white/80 px-3 py-1 text-xs text-cocoa-dark transition hover:border-coastal hover:text-coastal"
                >
                  {sq}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2">
              <input
                ref={fileInputRef}
                type="file"
                multiple
                accept=".pdf,.docx,.xlsx,.pptx,.txt,.md,.csv"
                className="hidden"
                onChange={handleUpload}
              />
              <button
                type="button"
                disabled={uploading}
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-1.5 rounded-xl border border-cocoa/25 bg-white/85 px-3 py-1.5 text-xs font-medium text-cocoa-dark hover:border-coastal hover:text-coastal"
              >
                <Paperclip className="h-3.5 w-3.5" />
                {uploading ? "Indexing..." : "Attach Documents"}
              </button>
              {uploadedFiles.length > 0 && (
                <>
                  <span className="inline-flex items-center gap-1 rounded-lg border border-coastal/35 bg-coastal-light px-2.5 py-1 font-mono text-xs text-coastal-dark">
                    <FileText className="h-3.5 w-3.5 text-coastal" />
                    {uploadedFiles.length} file{uploadedFiles.length > 1 ? "s" : ""}
                  </span>
                  <button
                    type="button"
                    onClick={handleClearDocs}
                    title="Clear uploaded documents"
                    className="rounded-lg border border-crimson/30 bg-crimson-light p-1.5 text-crimson hover:bg-crimson hover:text-white"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </>
              )}
            </div>
          </div>

          {errorMsg && (
            <div className="mt-3 rounded-xl border border-crimson/40 bg-crimson-light px-4 py-2.5 text-xs font-medium text-crimson-dark">
              {errorMsg}
            </div>
          )}
        </section>

        {/* Live Thinking & Step Processing */}
        <AnimatePresence>
          <ThinkingPipeline
            currentStep={thinkingStep}
            thoughts={thoughts}
            routeUsed={routeUsed}
          />
        </AnimatePresence>

        {/* Report Section */}
        <AnimatePresence>
          {report && (
            <motion.section
              initial={{ opacity: 0, y: 16 }}
              animate={{ opacity: 1, y: 0 }}
              className="glass-card mb-6 p-6 sm:p-8"
            >
              <div className="mb-5 flex flex-wrap items-center justify-between gap-3 border-b border-cocoa/15 pb-4">
                <div className="hidden items-center gap-6 text-xs font-medium text-cocoa-dark/85 md:flex">
            <a href="#workspace" className="transition hover:text-coastal">
              Workspace
            </a>
            <a href="#workflow" className="transition hover:text-coastal">
              Workflow
            </a>
            <a href="#capabilities" className="transition hover:text-coastal">
              Capabilities
            </a>
            <a href="#deliverables" className="transition hover:text-coastal">
              Deliverables
            </a>
          </div>

          <div className="flex items-center gap-2.5">
                  <BookOpen className="h-5 w-5 text-coastal" />
                  <h2 className="font-serif text-2xl font-semibold text-cocoa-ink">
                    Research Report
                  </h2>
                </div>
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() =>
                      downloadDocx("/api/download/report", "research_report.docx", downloadPayload)
                    }
                    className="inline-flex items-center gap-1.5 rounded-xl border border-cocoa/25 bg-white/85 px-3 py-1.5 text-xs font-medium text-cocoa-dark hover:border-coastal hover:text-coastal"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Report .docx
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      downloadDocx(
                        "/api/download/combined",
                        "complete_research.docx",
                        downloadPayload
                      )
                    }
                    className="inline-flex items-center gap-1.5 rounded-xl border border-cocoa/25 bg-white/85 px-3 py-1.5 text-xs font-medium text-cocoa-dark hover:border-coastal hover:text-coastal"
                  >
                    <Layers className="h-3.5 w-3.5" />
                    Full Package .docx
                  </button>
                </div>
              </div>

              <div
                className="report-prose"
                dangerouslySetInnerHTML={{ __html: marked.parse(report) as string }}
              />

              {sources.length > 0 && (
                <div className="mt-7 border-t border-cocoa/15 pt-5">
                  <div className="mb-3 font-mono text-xs font-semibold uppercase tracking-wider text-cocoa">
                    Sources ({sources.length})
                  </div>
                  <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
                    {sources.map((src, idx) => (
                      <a
                        key={idx}
                        href={src.startsWith("http") ? src : undefined}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="flex items-center gap-2 rounded-xl border border-cocoa/20 bg-white/80 px-3.5 py-2.5 text-xs text-cocoa-ink transition hover:border-coastal"
                      >
                        <span className="font-mono font-semibold text-crimson">[{idx + 1}]</span>
                        <span className="truncate">{src.replace(/^https?:\/\//, "")}</span>
                      </a>
                    ))}
                  </div>
                </div>
              )}
            </motion.section>
          )}
        </AnimatePresence>

        {/* Analytics CTA */}
        {report && !analyticsOpen && (
          <motion.section
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            className="glass-card mb-6 flex flex-wrap items-center justify-between gap-4 border-coastal/40 p-6"
          >
            <div>
              <h3 className="font-serif text-xl font-semibold text-cocoa-ink">
                Quantitative Analytics &amp; Entity Graph
              </h3>
              <p className="text-xs text-cocoa-dark/80 sm:text-sm">
                Extract key metrics, adaptive charts, and entity relationships from this report.
              </p>
            </div>
            <button
              type="button"
              disabled={analyticsLoading}
              onClick={runAnalytics}
              className="inline-flex items-center gap-2 rounded-2xl bg-crimson px-5 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-crimson-dark disabled:opacity-50"
            >
              <BarChart3 className="h-4 w-4" />
              {analyticsLoading ? "Analyzing..." : "Analyze Now"}
            </button>
          </motion.section>
        )}

        {/* Analytics & Knowledge Graph */}
        <AnimatePresence>
          {analyticsOpen && (
            <motion.div
              initial={{ opacity: 0, y: 16 }}
              animate={{ opacity: 1, y: 0 }}
              className="space-y-6"
            >
              <section className="glass-card p-6 sm:p-8">
                <div className="mb-5 flex flex-wrap items-center justify-between gap-3 border-b border-cocoa/15 pb-4">
                  <div className="hidden items-center gap-6 text-xs font-medium text-cocoa-dark/85 md:flex">
            <a href="#workspace" className="transition hover:text-coastal">
              Workspace
            </a>
            <a href="#workflow" className="transition hover:text-coastal">
              Workflow
            </a>
            <a href="#capabilities" className="transition hover:text-coastal">
              Capabilities
            </a>
            <a href="#deliverables" className="transition hover:text-coastal">
              Deliverables
            </a>
          </div>

          <div className="flex items-center gap-2.5">
                    <BarChart3 className="h-5 w-5 text-crimson" />
                    <h2 className="font-serif text-2xl font-semibold text-cocoa-ink">
                      Quantitative Evidence ({charts.length} charts)
                    </h2>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {hasMore && (
                      <button
                        type="button"
                        disabled={analyticsLoading}
                        onClick={loadMoreAnalytics}
                        className="rounded-xl border border-coastal/40 bg-coastal-light px-3 py-1.5 text-xs font-semibold text-coastal-dark hover:bg-coastal hover:text-white"
                      >
                        {analyticsLoading ? "Loading..." : "Load More"}
                      </button>
                    )}
                    <button
                      type="button"
                      disabled={analyticsLoading}
                      onClick={runAnalytics}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-cocoa/25 bg-white/85 px-3 py-1.5 text-xs font-medium text-cocoa-dark hover:border-coastal"
                    >
                      <RefreshCw className="h-3.5 w-3.5" />
                      Refresh
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        downloadDocx(
                          "/api/download/analytics",
                          "analytics_dashboard.docx",
                          downloadPayload
                        )
                      }
                      className="inline-flex items-center gap-1.5 rounded-xl border border-cocoa/25 bg-white/85 px-3 py-1.5 text-xs font-medium text-cocoa-dark hover:border-coastal"
                    >
                      <Download className="h-3.5 w-3.5" />
                      Analytics .docx
                    </button>
                  </div>
                </div>

                <ChartsPanel metrics={metrics} charts={charts} />
              </section>

              <section className="glass-card p-6 sm:p-8">
                <div className="mb-5 flex flex-wrap items-center justify-between gap-3 border-b border-cocoa/15 pb-4">
                  <div className="hidden items-center gap-6 text-xs font-medium text-cocoa-dark/85 md:flex">
            <a href="#workspace" className="transition hover:text-coastal">
              Workspace
            </a>
            <a href="#workflow" className="transition hover:text-coastal">
              Workflow
            </a>
            <a href="#capabilities" className="transition hover:text-coastal">
              Capabilities
            </a>
            <a href="#deliverables" className="transition hover:text-coastal">
              Deliverables
            </a>
          </div>

          <div className="flex items-center gap-2.5">
                    <Network className="h-5 w-5 text-cocoa" />
                    <h2 className="font-serif text-2xl font-semibold text-cocoa-ink">
                      Entity Relationship Graph
                    </h2>
                  </div>
                  <button
                    type="button"
                    onClick={() =>
                      downloadDocx("/api/download/graph", "knowledge_graph.docx", downloadPayload)
                    }
                    className="inline-flex items-center gap-1.5 rounded-xl border border-cocoa/25 bg-white/85 px-3 py-1.5 text-xs font-medium text-cocoa-dark hover:border-coastal"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Graph .docx
                  </button>
                </div>

                <KnowledgeGraph graphData={graphData} />
              </section>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Landing Sections: visible before research starts, disappear once research begins */}
        <AnimatePresence>
          {!hasSessionStarted && (
            <motion.div
              initial={{ opacity: 1 }}
              exit={{ opacity: 0, y: 12 }}
              transition={{ duration: 0.35, ease: [0.22, 1, 0.36, 1] }}
              className="space-y-10"
            >
              {/* Section: How the Research Engine Works */}
              <motion.section
                id="workflow"
          initial={{ opacity: 0, y: 18 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.15 }}
          transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
          className="glass-card p-7 sm:p-10"
        >
          <div className="mb-7 max-w-2xl space-y-2">
            <span className="font-mono text-[11px] font-semibold uppercase tracking-widest text-coastal">
              Research Methodology
            </span>
            <h2 className="font-serif text-2xl font-semibold text-cocoa-ink sm:text-3xl">
              Built for verifiable, citation-first synthesis.
            </h2>
            <p className="text-sm leading-relaxed text-cocoa-dark/85">
              Every query is routed through a stateful multi-step pipeline that balances live web
              discovery with your private document corpus.
            </p>
          </div>

          <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
            {[
              {
                img: "/images/method-routing.jpg",
                alt: "Intelligent routing coastal teal prism",
                icon: Globe,
                badgeClass: "bg-coastal text-white",
                title: "1. Intelligent Routing",
                desc: "Automatically determines whether to query live web search, your uploaded documents, or combine both into a hybrid synthesis.",
              },
              {
                img: "/images/method-citations.jpg",
                alt: "Grounded citations manuscript tabs",
                icon: ShieldCheck,
                badgeClass: "bg-crimson text-white",
                title: "2. Grounded Citations",
                desc: "Every key finding is tied to numbered inline references and verified source cards so you can audit claims in one click.",
              },
              {
                img: "/images/method-evidence.jpg",
                alt: "Adaptive evidence glass prisms",
                icon: Sparkles,
                badgeClass: "bg-cocoa text-white",
                title: "3. Adaptive Evidence",
                desc: "Extracts quantitative figures into 1–10 tailored charts and maps key organizations, concepts, and technologies into an interactive graph.",
              },
            ].map((card) => {
              const Icon = card.icon;
              return (
                <div
                  key={card.title}
                  className="group relative flex min-h-[270px] flex-col justify-end overflow-hidden rounded-2xl border border-white/75 shadow-sm"
                >
                  <img
                    src={card.img}
                    alt={card.alt}
                    className="absolute inset-0 h-full w-full object-cover transition duration-500 group-hover:scale-105"
                  />
                  <div className="absolute inset-0 bg-gradient-to-t from-white/95 via-white/78 to-white/25" />
                  <div className="relative z-10 p-5">
                    <div
                      className={`mb-3 inline-flex h-9 w-9 items-center justify-center rounded-xl shadow-sm ${card.badgeClass}`}
                    >
                      <Icon className="h-4 w-4" />
                    </div>
                    <h3 className="font-serif text-lg font-semibold text-cocoa-ink">
                      {card.title}
                    </h3>
                    <p className="mt-1.5 text-xs leading-relaxed text-cocoa-ink/85 sm:text-sm">
                      {card.desc}
                    </p>
                  </div>
                </div>
              );
            })}
          </div>
        </motion.section>

        {/* Section: Core Capabilities */}
        <motion.section
          id="capabilities"
          initial={{ opacity: 0, y: 18 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.15 }}
          transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
          className="grid grid-cols-1 gap-5 md:grid-cols-2"
        >
          <div className="glass-card flex flex-col justify-between overflow-hidden p-6">
            <div>
              <div className="relative mb-5 h-48 overflow-hidden rounded-2xl border border-white/70">
                <img
                  src="/images/card-documents.jpg"
                  alt="Research dossiers and glass tablet on cocoa wood desk"
                  className="h-full w-full object-cover transition duration-500 hover:scale-105"
                />
                <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-cocoa-ink/20 via-transparent to-transparent" />
              </div>
              <div className="mb-2 inline-flex items-center gap-2 font-mono text-[11px] font-semibold uppercase tracking-widest text-coastal">
                <Database className="h-4 w-4" />
                Private Document Intelligence
              </div>
              <h3 className="font-serif text-2xl font-semibold text-cocoa-ink">
                Analyze reports, spreadsheets, and decks in seconds.
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-cocoa-dark/85">
                Upload PDFs, Word documents, Excel workbooks, PowerPoint decks, Markdown, or CSV
                files. Documents are chunked, embedded locally, and prioritized as your primary
                source of truth.
              </p>
            </div>
            <div className="mt-5 flex flex-wrap gap-2">
              {[".PDF", ".DOCX", ".XLSX", ".PPTX", ".CSV", ".MD", ".TXT"].map((ext) => (
                <span
                  key={ext}
                  className="rounded-lg border border-cocoa/20 bg-white/80 px-2.5 py-1 font-mono text-xs font-medium text-cocoa-dark"
                >
                  {ext}
                </span>
              ))}
            </div>
          </div>

          <div className="glass-card flex flex-col justify-between overflow-hidden p-6">
            <div>
              <div className="relative mb-5 h-48 overflow-hidden rounded-2xl border border-white/70">
                <img
                  src="/images/card-analytics.jpg"
                  alt="Frosted coastal teal and crimson glass analytics sculptures"
                  className="h-full w-full object-cover transition duration-500 hover:scale-105"
                />
                <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-cocoa-ink/20 via-transparent to-transparent" />
              </div>
              <div className="mb-2 inline-flex items-center gap-2 font-mono text-[11px] font-semibold uppercase tracking-widest text-crimson">
                <BarChart3 className="h-4 w-4" />
                Decision-Ready Visuals
              </div>
              <h3 className="font-serif text-2xl font-semibold text-cocoa-ink">
                Charts chosen by the shape of your data.
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-cocoa-dark/85">
                Instead of forcing every topic into a fixed template, analytics adapts to what your
                report actually contains—time-series lines, grouped comparisons, stacked breakdowns,
                or multi-axis radar profiles.
              </p>
            </div>
            <div className="mt-5 flex flex-wrap gap-2">
              {["Time-Series", "Grouped Bar", "Stacked Breakdown", "Radar", "Entity Graph"].map(
                (tag) => (
                  <span
                    key={tag}
                    className="rounded-lg border border-coastal/25 bg-coastal-light px-2.5 py-1 font-mono text-xs font-medium text-coastal-dark"
                  >
                    {tag}
                  </span>
                )
              )}
            </div>
          </div>
        </motion.section>

        {/* Section: Export Deliverables */}
        <motion.section
          id="deliverables"
          initial={{ opacity: 0, y: 18 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.15 }}
          transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
          className="glass-card p-7 sm:p-10"
        >
          <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
            <div className="max-w-xl space-y-2">
              <span className="font-mono text-[11px] font-semibold uppercase tracking-widest text-cocoa">
                Export &amp; Sharing
              </span>
              <h2 className="font-serif text-2xl font-semibold text-cocoa-ink sm:text-3xl">
                One-click Microsoft Word deliverables.
              </h2>
            </div>
            <a
              href="#workspace"
              className="rounded-xl bg-coastal px-4 py-2 text-xs font-semibold text-white transition hover:bg-coastal-dark"
            >
              Start a Research Session
            </a>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {[
              {
                icon: BookOpen,
                title: "Research Report",
                desc: "Executive summary, findings, challenges, recommendations, and full citations.",
              },
              {
                icon: FileSpreadsheet,
                title: "Analytics Brief",
                desc: "Key quantitative metrics paired with native embedded Word charts.",
              },
              {
                icon: Network,
                title: "Knowledge Graph",
                desc: "Structured entity directory and relationship map for reference.",
              },
              {
                icon: Layers,
                title: "Full Package",
                desc: "Combined dossier with table of contents, report, charts, and graph.",
              },
            ].map((item) => {
              const Icon = item.icon;
              return (
                <div
                  key={item.title}
                  className="rounded-2xl border border-cocoa/15 bg-white/75 p-4"
                >
                  <Icon className="mb-2.5 h-5 w-5 text-coastal" />
                  <div className="text-sm font-semibold text-cocoa-ink">{item.title}</div>
                  <p className="mt-1 text-xs leading-relaxed text-cocoa-dark/80">{item.desc}</p>
                </div>
              );
            })}
          </div>
        </motion.section>

                {/* Footer */}
                <footer className="glass-card flex flex-wrap items-center justify-between gap-4 px-6 py-5 text-xs text-cocoa-dark/80">
                  <div className="flex items-center gap-2.5">
                    <Compass className="h-4 w-4 text-coastal" />
                    <span className="font-serif text-sm font-semibold text-cocoa-ink">D Tuning</span>
                    <span>· Verifiable Autonomous Research &amp; Analytics</span>
                  </div>
                  <div className="flex items-center gap-5 font-mono text-[11px]">
                    <a href="#workspace" className="hover:text-coastal">
                      Workspace
                    </a>
                    <a href="#workflow" className="hover:text-coastal">
                      Workflow
                    </a>
                    <a href="#capabilities" className="hover:text-coastal">
                      Capabilities
                    </a>
                    <a href="#deliverables" className="hover:text-coastal">
                      Deliverables
                    </a>
                  </div>
                </footer>
            </motion.div>
          )}
        </AnimatePresence>
      </main>
    </div>
  );
}
