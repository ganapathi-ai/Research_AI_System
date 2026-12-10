import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        coastal: {
          DEFAULT: "#1686A8",
          dark: "#10657F",
          light: "#E6F4F8",
        },
        crimson: {
          DEFAULT: "#D71927",
          dark: "#A9121D",
          light: "#FCE8EA",
        },
        cocoa: {
          DEFAULT: "#8B5A3C",
          dark: "#5E3B26",
          ink: "#231914",
          paper: "#FAF7F4",
          sand: "#F1EAE3",
        },
      },
      fontFamily: {
        serif: ["Newsreader", "Georgia", "serif"],
        sans: ["Inter", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "monospace"],
      },
    },
  },
  plugins: [],
};

export default config;
