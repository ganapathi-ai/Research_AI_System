"use client";

import React, { useEffect, useMemo, useRef } from "react";
import { Network } from "vis-network";

export interface GraphData {
  nodes: Array<{ id: string; label?: string; type?: string }>;
  edges: Array<{ source: string; target: string; label?: string }>;
}

const TYPE_COLORS: Record<string, string> = {
  concept: "#1686A8",
  organization: "#8B5A3C",
  technology: "#D71927",
  person: "#10657F",
  location: "#5E3B26",
};

export default function KnowledgeGraph({ graphData }: { graphData: GraphData | null }) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const networkRef = useRef<Network | null>(null);

  const sanitized = useMemo(() => {
    if (!graphData || !graphData.nodes) return { nodes: [], edges: [] };
    const seen = new Set<string>();
    const nodes = graphData.nodes.filter((n) => {
      if (!n?.id || seen.has(n.id)) return false;
      seen.add(n.id);
      return true;
    });
    const edgeSeen = new Set<string>();
    const edges = (graphData.edges || []).filter((e) => {
      if (!e?.source || !e?.target || e.source === e.target) return false;
      if (!seen.has(e.source) || !seen.has(e.target)) return false;
      const key = `${e.source}->${e.target}:${e.label || ""}`;
      if (edgeSeen.has(key)) return false;
      edgeSeen.add(key);
      return true;
    });
    return { nodes, edges };
  }, [graphData]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || sanitized.nodes.length === 0) return;

    const nodes = sanitized.nodes.map((n) => ({
      id: n.id,
      label: n.label || n.id,
      title: `${n.label || n.id} (${n.type || "concept"})`,
      color: {
        background: "#FFFFFF",
        border: TYPE_COLORS[n.type || "concept"] || "#1686A8",
        highlight: { background: "#E6F4F8", border: "#D71927" },
      },
      font: { color: "#1E1713", face: "Inter, sans-serif", size: 13 },
      borderWidth: 2,
      shape: "box",
      margin: { top: 10, right: 12, bottom: 10, left: 12 },
    }));

    const edges = sanitized.edges.map((e) => ({
      from: e.source,
      to: e.target,
      label: e.label || "",
      arrows: "to",
      color: { color: "#8B5A3C", highlight: "#D71927" },
      font: { color: "#5E3B26", size: 10, strokeWidth: 0, face: "JetBrains Mono, monospace" },
      smooth: { enabled: true, type: "cubicBezier", roundness: 0.4 },
    }));

    const net = new Network(
      el,
      { nodes, edges },
      {
        physics: {
          stabilization: { iterations: 120 },
          barnesHut: { gravitationalConstant: -2700, springLength: 165 },
        },
        interaction: { hover: true, tooltipDelay: 150 },
      }
    );
    networkRef.current = net;

    return () => {
      net.destroy();
      networkRef.current = null;
    };
  }, [sanitized]);

  if (sanitized.nodes.length === 0) {
    return (
      <div className="rounded-2xl border border-dashed border-cocoa/25 bg-white/60 p-8 text-center text-sm text-cocoa-dark/75">
        Run research and click Analyze Now to populate the entity relationship graph.
      </div>
    );
  }

  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] text-cocoa-dark">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm border-2 border-coastal bg-white" />
            Concept
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm border-2 border-cocoa bg-white" />
            Organization
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm border-2 border-crimson bg-white" />
            Technology
          </span>
          <span className="text-cocoa/60">
            · {sanitized.nodes.length} entities · {sanitized.edges.length} relationships
          </span>
        </div>

        <div className="flex gap-2">
          <button
            type="button"
            className="rounded-lg border border-cocoa/20 bg-white/80 px-3 py-1 font-mono text-xs text-cocoa-dark hover:border-coastal hover:text-coastal"
            onClick={() =>
              networkRef.current?.moveTo({ scale: (networkRef.current.getScale() || 1) * 1.2 })
            }
          >
            Zoom +
          </button>
          <button
            type="button"
            className="rounded-lg border border-cocoa/20 bg-white/80 px-3 py-1 font-mono text-xs text-cocoa-dark hover:border-coastal hover:text-coastal"
            onClick={() =>
              networkRef.current?.moveTo({ scale: (networkRef.current.getScale() || 1) * 0.8 })
            }
          >
            Zoom −
          </button>
          <button
            type="button"
            className="rounded-lg border border-cocoa/20 bg-white/80 px-3 py-1 font-mono text-xs text-cocoa-dark hover:border-coastal hover:text-coastal"
            onClick={() => networkRef.current?.fit({ animation: true })}
          >
            Reset View
          </button>
        </div>
      </div>
      <div
        ref={containerRef}
        className="h-[520px] w-full rounded-2xl border border-cocoa/15 bg-white/70"
      />
    </div>
  );
}
