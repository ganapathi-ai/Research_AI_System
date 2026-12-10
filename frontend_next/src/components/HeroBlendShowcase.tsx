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
      <div className="max-w-2xl space-y-4">
        <span className="inline-flex items-center gap-2 rounded-full border border-white/25 bg-crimson px-3.5 py-1 font-mono text-[11px] font-semibold uppercase tracking-widest text-white shadow-sm">
          <span className="h-1.5 w-1.5 rounded-full bg-white" />
          Autonomous Research Workspace
        </span>
        <h1
          className="font-serif font-semibold leading-[1.06] tracking-tight text-white drop-shadow-sm"
          style={{ fontSize: "clamp(2.35rem, 4.8vw, 3.9rem)" }}
        >
          Turn complex sources into{" "}
          <span className="text-[#FAF7F4] underline decoration-crimson decoration-2 underline-offset-8">
            verifiable
          </span>{" "}
          insight.
        </h1>
        <p className="max-w-xl text-sm font-normal leading-relaxed text-white/90 sm:text-base">
          Search live web sources and your own documents together, trace every claim to its
          citation, and explore structured analytics and entity relationships.
        </p>
      </div>
    </motion.section>
  );
}
