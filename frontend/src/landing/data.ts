// Every number here comes from a real run in this repository.
// Sources: runs/optimizer_sim_balanced.md (offline replay, cal split, n = 279),
// runs/controller_replay.md (LTT gate fitted on cal-A n = 141, measured on cal-B n = 141),
// runs/reliability_report.md (confidence scorer on 2,163 cal rows).

export type Route = { name: string; short: string; success: number; cost: number; latency: number; ours?: boolean; ceiling?: boolean };

export const ROUTES: Route[] = [
  { name: "JustEnough optimizer", short: "JustEnough", success: 77.8, cost: 0.3926, latency: 1.39, ours: true },
  { name: "Max: retrieval + GPT-OSS 120B + verifier", short: "Max pipeline", success: 76.0, cost: 0.7009, latency: 1.74 },
  { name: "Heuristic router", short: "Heuristic", success: 71.0, cost: 0.0417, latency: 6.28 },
  { name: "Retrieval + Gemma 26B", short: "RAG-M", success: 67.0, cost: 0.0594, latency: 8.66 },
  { name: "GPT-OSS 120B alone", short: "Fixed-L", success: 64.9, cost: 0.096, latency: 0.54 },
  { name: "Gemma 26B with thinking", short: "Fixed-M think", success: 57.7, cost: 0.0668, latency: 9.95 },
  { name: "Gemma 26B alone", short: "Fixed-M", success: 55.2, cost: 0.058, latency: 8.74 },
  { name: "Qwen3 1.7B on the laptop", short: "Fixed-S", success: 43.0, cost: 0, latency: 1.03 },
];
export const ORACLE = { success: 93.5, cost: 0.0449 };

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
  success: 77.8,
  cost: 0.39,
  maxCost: 0.70,
  maxSuccess: 76.0,
  cheaper: Math.round((1 - 0.3926 / 0.7009) * 100), // 44
  n: 279,
  local: 134,
  plannerP50ms: 0.09,
  auc: 0.867,
  ece: 0.034,
};

// Where the optimizer sent the 279 replayed questions.
export const MIX = [
  { id: "T1", label: "Calculator", sub: "exact arithmetic", n: 17, tier: "tool", color: "#6ff0c0" },
  { id: "T1d", label: "Date and unit tool", sub: "calendar maths", n: 10, tier: "tool", color: "#6ff0c0" },
  { id: "T1db", label: "Database lookup", sub: "typed API call", n: 31, tier: "tool", color: "#6ff0c0" },
  { id: "T2", label: "Qwen3 1.7B", sub: "on the laptop", n: 76, tier: "local", color: "#9be7ff" },
  { id: "T7", label: "GPT-OSS 120B", sub: "strong cloud model", n: 109, tier: "cloud", color: "#ffb84d" },
  { id: "T8", label: "Retrieval + 120B + verifier", sub: "the full pipeline", n: 36, tier: "cloud", color: "#ff8a6b" },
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
