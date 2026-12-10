"use client";

import React from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Brain, CheckCircle2, Compass, FileSearch, Sparkles } from "lucide-react";

export interface ThinkingStep {
  id: number;
  title: string;
  detail: string;
  img: string;
  alt: string;
}

const STEPS: ThinkingStep[] = [
  {
    id: 1,
    title: "Intent & Route Analysis",
    detail: "Classifying query scope across web indices, uploaded documents, or hybrid synthesis.",
    img: "/images/step-01-routing.jpg",
    alt: "Coastal teal directional glass lens",
  },
  {
    id: 2,
    title: "Multi-Source Retrieval",
    detail: "Querying web search and semantic document chunks for primary evidence.",
    img: "/images/step-02-retrieval.jpg",
    alt: "Archival folios and translucent data cards",
  },
  {
    id: 3,
    title: "Evidence Cross-Referencing",
    detail: "Verifying claims, resolving contradictions, and aligning inline citations.",
    img: "/images/method-citations.jpg",
    alt: "Manuscript pages with citation tabs",
  },
  {
    id: 4,
    title: "Structured Report Synthesis",
    detail: "Composing executive summary, key findings, challenges, and recommendations.",
    img: "/images/card-documents.jpg",
    alt: "Bound research dossiers on cocoa wood",
  },
];

interface ThinkingPipelineProps {
  currentStep: number;
  thoughts: string[];
  routeUsed?: string;
}

export default function ThinkingPipeline({
  currentStep,
  thoughts,
  routeUsed,
}: ThinkingPipelineProps) {
  if (currentStep === 0) return null;

  const isRunning = currentStep >= 1 && currentStep <= 4;
  const icons = [Compass, FileSearch, Brain, Sparkles];

  return (
    <motion.section
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -10 }}
      transition={{ duration: 0.35, ease: [0.22, 1, 0.36, 1] }}
      className="glass-card mb-6 p-6"
    >
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2 border-b border-cocoa/15 pb-3.5">
        <div className="flex items-center gap-2.5">
          <span
            className={`inline-flex h-2.5 w-2.5 rounded-full ${
              isRunning ? "animate-pulse bg-crimson" : "bg-coastal"
            }`}
          />
          <h3 className="font-serif text-xl font-semibold text-cocoa-ink">
            {isRunning ? "Agent Thinking & Step Processing" : "Processing Complete"}
          </h3>
        </div>
        {routeUsed && (
          <span className="rounded-full border border-coastal/30 bg-coastal-light px-3 py-0.5 font-mono text-xs font-medium text-coastal-dark">
            Route: {routeUsed}
          </span>
        )}
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
        {STEPS.map((step, idx) => {
          const Icon = icons[idx];
          const isDone = currentStep > step.id;
          const isActive = currentStep === step.id;

          return (
            <motion.div
              key={step.id}
              layout
              className={`group relative flex min-h-[195px] flex-col justify-between overflow-hidden rounded-2xl border p-4 transition-all ${
                isActive
                  ? "border-coastal shadow-md ring-1 ring-coastal/40"
                  : isDone
                  ? "border-cocoa/35 shadow-sm"
                  : "border-white/60 opacity-75"
              }`}
            >
              {/* Step Background Image + Smooth Frosted Overlay */}
              <img
                src={step.img}
                alt={step.alt}
                className="absolute inset-0 h-full w-full object-cover transition duration-500 group-hover:scale-105"
              />
              <div
                className="absolute inset-0 transition-colors duration-300"
                style={{
                  background: isActive
                    ? "linear-gradient(180deg, rgba(230,244,248,0.72) 0%, rgba(255,255,255,0.92) 70%)"
                    : isDone
                    ? "linear-gradient(180deg, rgba(255,255,255,0.62) 0%, rgba(250,247,244,0.92) 72%)"
                    : "linear-gradient(180deg, rgba(255,255,255,0.74) 0%, rgba(255,255,255,0.94) 75%)",
                }}
              />

              {isActive && (
                <motion.div
                  className="absolute inset-x-0 top-0 z-20 h-1 bg-gradient-to-r from-coastal via-crimson to-cocoa"
                  initial={{ x: "-100%" }}
                  animate={{ x: "100%" }}
                  transition={{ repeat: Infinity, duration: 1.4, ease: "linear" }}
                />
              )}

              <div className="relative z-10 mb-2 flex items-center justify-between">
                <span className="rounded-md bg-white/85 px-2 py-0.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-cocoa-ink">
                  Step 0{step.id}
                </span>
                {isDone ? (
                  <CheckCircle2 className="h-4 w-4 text-coastal" />
                ) : (
                  <Icon
                    className={`h-4 w-4 ${
                      isActive ? "animate-pulse text-crimson" : "text-cocoa/60"
                    }`}
                  />
                )}
              </div>

              <div className="relative z-10 mt-auto">
                <div className="text-sm font-semibold text-cocoa-ink">{step.title}</div>
                <p className="mt-1 text-xs leading-relaxed text-cocoa-ink/85">{step.detail}</p>
              </div>
            </motion.div>
          );
        })}
      </div>

      <AnimatePresence>
        {thoughts.length > 0 && (
          <motion.div
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: "auto" }}
            className="mt-4 rounded-2xl border border-cocoa/15 bg-white/75 px-4 py-3"
          >
            <div className="mb-1.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-cocoa">
              Live Reasoning Trace
            </div>
            <div className="space-y-1 font-mono text-xs text-cocoa-ink/90">
              {thoughts.map((line, i) => (
                <motion.div
                  key={i}
                  initial={{ opacity: 0, x: -6 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ duration: 0.25 }}
                  className="flex items-start gap-2"
                >
                  <span className="text-coastal">›</span>
                  <span>{line}</span>
                </motion.div>
              ))}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.section>
  );
}
