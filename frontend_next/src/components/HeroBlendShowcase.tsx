"use client";

import React from "react";
import { motion } from "framer-motion";

export default function HeroBlendShowcase() {
  return (
    <motion.section
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
      className="relative px-6 py-6 sm:px-8 sm:py-8"
    >
      {/* Smooth, edge-less contrast veil aligned with the content column */}
      <div
        className="pointer-events-none absolute inset-0 -z-10"
        style={{
          background:
            "radial-gradient(ellipse 85% 95% at 32% 52%, rgba(250,247,244,0.82) 0%, rgba(250,247,244,0.52) 48%, rgba(250,247,244,0) 85%)",
        }}
      />

      <div className="max-w-2xl space-y-4">
        <span className="inline-flex items-center gap-2 rounded-full border border-crimson/25 bg-white/85 px-3.5 py-1 font-mono text-[11px] font-semibold uppercase tracking-widest text-crimson shadow-sm backdrop-blur-md">
          <span className="h-1.5 w-1.5 rounded-full bg-crimson" />
          Autonomous Research Workspace
        </span>
        <h1
          className="font-serif font-semibold leading-[1.06] tracking-tight text-cocoa-ink"
          style={{
            fontSize: "clamp(2.35rem, 4.8vw, 3.85rem)",
            textShadow: "0 1px 18px rgba(255,255,255,0.7)",
          }}
        >
          Turn complex sources into{" "}
          <span className="text-coastal underline decoration-crimson/70 decoration-2 underline-offset-8">
            verifiable
          </span>{" "}
          insight.
        </h1>
        <p
          className="max-w-xl text-sm font-medium leading-relaxed text-cocoa-ink/90 sm:text-base"
          style={{ textShadow: "0 1px 12px rgba(255,255,255,0.8)" }}
        >
          Search live web sources and your own documents together, trace every claim to its
          citation, and explore structured analytics and entity relationships.
        </p>
      </div>
    </motion.section>
  );
}
