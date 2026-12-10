"use client";

import React, { useEffect, useRef } from "react";
import Chart, { ChartType } from "chart.js/auto";
import { motion } from "framer-motion";

export interface ChartSpec {
  title: string;
  type?: string;
  labels: string[];
  datasets: Array<{
    label?: string;
    data: number[];
  }>;
  description?: string;
  source_urls?: string[];
  source_url?: string;
}

const PALETTE = [
  "#1686A8", // Coastal Teal Blue
  "#8B5A3C", // Warm Cocoa Brown
  "#D71927", // Classic Crimson Red
];

function ChartCard({ chart, index }: { chart: ChartSpec; index: number }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    let type: string = chart.type || "bar";
    const isStacked = type === "stacked_bar";
    if (type === "grouped_bar" || type === "stacked_bar") type = "bar";
    if (type === "multi_line") type = "line";

    const isCyclic = type === "pie" || type === "doughnut" || type === "polarArea";
    const isRadar = type === "radar";

    const datasets = (chart.datasets || []).map((ds, idx) => {
      const color = PALETTE[idx % PALETTE.length];
      return {
        label: ds.label || `Series ${idx + 1}`,
        data: ds.data || [],
        backgroundColor: isCyclic
          ? (chart.labels || []).map((_, i) => PALETTE[i % PALETTE.length])
          : isRadar || type === "line"
          ? `${color}26`
          : color,
        borderColor: isCyclic ? "#FFFFFF" : color,
        borderWidth: 2,
        tension: 0.35,
        fill: type === "line" && (chart.datasets || []).length === 1,
      };
    });

    const instance = new Chart(canvas.getContext("2d")!, {
      type: type as ChartType,
      data: {
        labels: chart.labels || [],
        datasets,
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            display: isCyclic || isRadar || datasets.length > 1,
            labels: {
              color: "#5E3B26",
              font: { family: "Inter, sans-serif", size: 11 },
              boxWidth: 10,
              padding: 12,
            },
          },
          tooltip: {
            backgroundColor: "#231914",
            titleColor: "#FAF7F4",
            bodyColor: "#F1EAE3",
          },
        },
        scales:
          isCyclic || isRadar
            ? isRadar
              ? {
                  r: {
                    grid: { color: "rgba(139,90,60,0.16)" },
                    angleLines: { color: "rgba(139,90,60,0.16)" },
                    pointLabels: { color: "#5E3B26", font: { size: 11 } },
                    ticks: { display: false },
                  },
                }
              : {}
            : {
                x: {
                  stacked: isStacked,
                  grid: { color: "rgba(139,90,60,0.08)" },
                  ticks: { color: "#5E3B26", font: { size: 11 } },
                },
                y: {
                  stacked: isStacked,
                  grid: { color: "rgba(139,90,60,0.08)" },
                  ticks: { color: "#5E3B26", font: { size: 11 } },
                },
              },
      },
    });

    return () => instance.destroy();
  }, [chart]);

  const sources = chart.source_urls || (chart.source_url ? [chart.source_url] : []);

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.2 }}
      transition={{ duration: 0.35, delay: index * 0.05, ease: [0.22, 1, 0.36, 1] }}
      className="flex flex-col gap-3 rounded-2xl border border-cocoa/15 bg-white/75 p-5"
    >
      <div className="flex items-start justify-between gap-2">
        <h4 className="text-sm font-semibold text-cocoa-ink">{chart.title}</h4>
        <span className="rounded-full border border-coastal/30 bg-coastal-light px-2.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-coastal-dark">
          {chart.type || "bar"}
        </span>
      </div>
      {chart.description && (
        <p className="text-xs leading-relaxed text-cocoa-dark/80">{chart.description}</p>
      )}
      {sources.length > 0 && (
        <div className="flex flex-wrap gap-1.5">
          {sources.map((url, idx) => (
            <a
              key={idx}
              href={url.startsWith("http") ? url : undefined}
              target="_blank"
              rel="noopener noreferrer"
              className="rounded-full border border-cocoa/20 bg-white px-2.5 py-0.5 font-mono text-[10px] text-coastal hover:border-coastal"
            >
              {url.replace(/^https?:\/\//, "").slice(0, 34)}
            </a>
          ))}
        </div>
      )}
      <div className="relative h-64 w-full">
        <canvas ref={canvasRef} />
      </div>
    </motion.div>
  );
}

export default function ChartsPanel({
  metrics,
  charts,
}: {
  metrics: string[];
  charts: ChartSpec[];
}) {
  if ((!metrics || metrics.length === 0) && (!charts || charts.length === 0)) {
    return (
      <div className="rounded-2xl border border-dashed border-cocoa/25 bg-white/60 p-8 text-center text-sm text-cocoa-dark/75">
        No structured quantitative metrics or charts could be extracted from this report.
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {metrics && metrics.length > 0 && (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {metrics.map((raw, idx) => {
            const parts = String(raw)
              .split("|")
              .map((s) => s.trim());
            const main = parts[0] || "";
            const urls = parts.slice(1).filter(Boolean);
            const [valPart, ...descParts] = main.split("—");

            const accentClass =
              idx % 3 === 0
                ? "border-t-coastal text-coastal"
                : idx % 3 === 1
                ? "border-t-cocoa text-cocoa"
                : "border-t-crimson text-crimson";

            return (
              <motion.div
                key={idx}
                initial={{ opacity: 0, y: 10 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true }}
                transition={{ duration: 0.3, delay: idx * 0.04 }}
                className={`flex flex-col gap-2 rounded-2xl border border-cocoa/15 border-t-4 bg-white/75 p-4 ${accentClass}`}
              >
                <div className="font-mono text-2xl font-bold leading-tight">
                  {valPart?.trim()}
                </div>
                <div className="text-xs leading-relaxed text-cocoa-ink/85">
                  {descParts.join("—").trim() || main}
                </div>
                {urls.length > 0 && (
                  <div className="mt-auto flex flex-wrap gap-1 pt-1">
                    {urls.map((u, i) => (
                      <a
                        key={i}
                        href={u.startsWith("http") ? u : undefined}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="rounded-full border border-cocoa/20 bg-white px-2 py-0.5 font-mono text-[10px] text-coastal hover:border-coastal"
                      >
                        {u.replace(/^https?:\/\//, "").slice(0, 26)}
                      </a>
                    ))}
                  </div>
                )}
              </motion.div>
            );
          })}
        </div>
      )}

      {charts && charts.length > 0 && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          {charts.map((chart, idx) => (
            <ChartCard key={`${chart.title}-${idx}`} chart={chart} index={idx} />
          ))}
        </div>
      )}
    </div>
  );
}
