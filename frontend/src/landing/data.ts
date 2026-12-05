// Every number here comes from a real run in this repository.
// Sources: runs/bench/final.json (150 held-out test questions, live through the gateway),
// runs/controller_replay.md (LTT gate fitted on cal-A n = 141, measured on cal-B n = 141),
// runs/reliability_report.md (confidence scorer on 2,163 cal rows).

export type Route = { name: string; short: string; success: number; cost: number; latency: number; ours?: boolean; ceiling?: boolean };

export const ROUTES: Route[] = [
  { name: "JustEnough (balanced policy)", short: "JustEnough", success: 87.3, cost: 0.5273, latency: 2.90, ours: true },
  { name: "Max: retrieval + GPT-OSS 120B + verifier", short: "Max pipeline", success: 77.3, cost: 1.6402, latency: 12.31 },
  { name: "Heuristic router", short: "Heuristic", success: 75.3, cost: 0.0488, latency: 7.39 },
  { name: "GPT-OSS 120B alone", short: "Fixed-L", success: 70.0, cost: 0.1008, latency: 8.37 },
  { name: "Gemma 4 26B alone", short: "Fixed-M", success: 60.0, cost: 0.0637, latency: 9.47 },
  { name: "Max pipeline, local models only", short: "Max-Local", success: 58.0, cost: 0, latency: 23.45 },
  { name: "Qwen3 1.7B on the laptop", short: "Fixed-S", success: 48.7, cost: 0.0112, latency: 2.30 },
];
/** Cheapest correct route per item: the ceiling, on the 141 test items with every route labelled. */
export const ORACLE = { success: 94.3, cost: 0.0185 };

/** Final benchmark: 150 held-out test questions, live through the gateway (runs/bench/final.json). */
export const TEST = {
  n: 150,
  success: 87.3,
  maxSuccess: 77.3,
  cost: 0.5273,
  maxCost: 1.6402,
  cheaper: Math.round((1 - 0.5273 / 1.6402) * 100), // 68
  local: 68, // routes T1, T1d, T1db, T2: 7 + 5 + 16 + 40
};

export const HEADLINE = {
  success: TEST.success,
  cost: TEST.cost,
  maxCost: TEST.maxCost,
  maxSuccess: TEST.maxSuccess,
  cheaper: TEST.cheaper,
  n: TEST.n,
  local: TEST.local,
  plannerP50ms: 0.09,
  auc: 0.867,
  ece: 0.034,
};

// Where JustEnough sent the 150 test questions (runs/bench/final.json route mix).
export const MIX = [
  { id: "T1", label: "Calculator", sub: "exact arithmetic", n: 7, tier: "tool", color: "#6ff0c0" },
  { id: "T1d", label: "Date and unit tool", sub: "calendar maths", n: 5, tier: "tool", color: "#6ff0c0" },
  { id: "T1db", label: "Database lookup", sub: "typed API call", n: 16, tier: "tool", color: "#6ff0c0" },
  { id: "T2", label: "Qwen3 1.7B", sub: "on the laptop", n: 40, tier: "local", color: "#9be7ff" },
  { id: "T4", label: "Retrieval + Gemma 26B", sub: "mid-size cloud model", n: 2, tier: "cloud", color: "#c9b6ff" },
  { id: "T7", label: "GPT-OSS 120B", sub: "strong cloud model", n: 56, tier: "cloud", color: "#ffb84d" },
  { id: "T8", label: "Retrieval + 120B + verifier", sub: "the full pipeline", n: 24, tier: "cloud", color: "#ff8a6b" },
] as const;

// LTT gate: requested error alpha -> threshold, held-out error among accepted, coverage.
export const GATE = [
  { alpha: 0.05, certified: false, tau: 1, err: null, cov: 0 },
  { alpha: 0.08, certified: false, tau: 1, err: null, cov: 0 },
  { alpha: 0.1, certified: true, tau: 0.9, err: 3.8, cov: 36.9 },
  { alpha: 0.15, certified: true, tau: 0.9, err: 3.8, cov: 36.9 },
  { alpha: 0.2, certified: true, tau: 0.625, err: 13.8, cov: 92.2 },
  { alpha: 0.3, certified: true, tau: 0.3, err: 19.1, cov: 100 },
];

export const PROVIDERS = [
  { name: "Ollama", what: "Qwen3 1.7B, Qwen3 4B, Llama 3.2 3B", where: "on the laptop", icon: "/assets/icons/ollama.svg" },
  { name: "Gemini API", what: "Gemma 4 26B, Gemma 4 31B", where: "free tier", icon: "/assets/icons/gemini.svg" },
  { name: "Groq", what: "GPT-OSS 120B, GPT-OSS 20B", where: "free tier", icon: "/assets/icons/groq.svg" },
  { name: "Cohere", what: "Command A verifier", where: "trial key", icon: "/assets/icons/cohere.svg" },
];
