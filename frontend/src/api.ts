/// <reference types="vite/client" />
// The gateway's address. Empty in development (Vite proxies /v1 to :8000); in production
// VITE_API_BASE points at the deployed backend, e.g. https://<user>-justenough.hf.space
export const API_BASE = ((import.meta.env.VITE_API_BASE as string | undefined) ?? "").replace(/\/$/, "");
export const api = (path: string) => (path.startsWith("/v1") ? API_BASE + path : path);

// Thin client for the JustEnough gateway. All calls are same-origin (/v1/...);
// Vite proxies them in development and nginx does in Docker.

export type Need = {
  reasoning: number;
  info_dependency: number;
  tool: number;
  tool_type: string | null;
  modality: string;
  risk: number;
  risk_class: string;
  uncertainty: number;
  privacy: string;
};

export type Route = {
  route: string;
  p_success: number;
  p_source: string;
  est_cost_usd: number;
  est_latency_ms: number;
  est_latency_p95_ms: number;
  utility: number;
  feasible: boolean;
  rejected_because: string | null;
};

export type PlanGraph = {
  step: number;
  label: string;
  template: string;
  nodes: { id: string; node: string; optional: boolean }[];
  edges: { src: string; dst: string; port: string }[];
  output: string;
};

export type NodeRun = {
  node: string;
  type: string;
  status: string;
  ms: number;
  cost_usd: number;
  model: string | null;
  signals?: Record<string, number>;
};

export type Replan = {
  step: number;
  diagnosis: string;
  evidence: string;
  repair: string;
  p_before: number;
  expected_p_after: number;
  expected_gain: number;
  est_cost_usd: number;
  actual_p_after: number | null;
  actual_cost_usd: number | null;
  accepted_after: boolean | null;
};

export type XJ = {
  trace_id: string;
  route: string;
  accepted?: boolean;
  abstained?: boolean;
  below_guarantee?: boolean;
  p_correct?: number;
  tau?: number | null;
  alpha?: number;
  cost_usd: number;
  shadow_cost_usd?: number;
  latency_ms: number;
  need?: Need;
  estimate?: {
    p_success: Record<string, number>;
    neighbours: { id: string; sim: number; text: string; outcomes: Record<string, number> }[];
    why: Record<string, [string, number][]>;
    privacy: { level: string; kinds: string[] };
    ms: number;
  };
  decision?: { chosen: Route; routes_not_taken: Route[]; planner_ms: number; why: string[]; policy: string };
  replans?: Replan[];
  plans?: PlanGraph[];
  nodes?: NodeRun[];
  notes?: string[];
  passthrough?: boolean;
  cold_start?: boolean;
};

export type Completion = { answer: string; x: XJ };

export type Policy = {
  policy: string;
  alpha?: number;
  max_cost_usd?: number;
  max_latency_ms?: number;
  allow_abstain?: boolean;
  privacy?: string;
  domain?: string;
};

export async function ask(question: string, policy: Policy, model = "justenough", image?: string, traceId?: string): Promise<Completion> {
  const content: unknown = image
    ? [{ type: "text", text: question }, { type: "image_url", image_url: { url: image } }]
    : question;
  const r = await fetch(api("/v1/chat/completions"), {
    method: "POST",
    headers: { "Content-Type": "application/json", ...(traceId ? { "X-Request-Id": traceId } : {}) },
    body: JSON.stringify({ model, messages: [{ role: "user", content }], x_justenough: policy }),
  });
  if (!r.ok) throw new Error(`${r.status}: ${await r.text()}`);
  const j = await r.json();
  return { answer: j.choices[0].message.content, x: j.x_justenough };
}

export async function replay(traceId: string, preset: string, policy: Record<string, unknown>) {
  const r = await fetch(api("/v1/replay"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ trace_id: traceId, preset, policy }),
  });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export async function feedback(traceId: string, correct: boolean) {
  await fetch(api("/v1/feedback"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ trace_id: traceId, correct }),
  });
}

export async function getJSON<T>(path: string): Promise<T | null> {
  try {
    const r = await fetch(api(path));
    // reports written by Python may carry NaN, which JSON.parse rejects
    return r.ok ? (JSON.parse((await r.text()).replace(/\bNaN\b/g, "null")) as T) : null;
  } catch {
    return null;
  }
}

export const usd = (v: number | undefined) =>
  v === undefined ? "–" : v === 0 ? "$0" : v < 0.001 ? `$${v.toFixed(7).replace(/0+$/, "")}` : `$${v.toFixed(4)}`;

/** Model answers arrive as markdown with LaTeX; show them as plain readable text. */
export const tidy = (t: string) =>
  t.replace(/\$\$?/g, "").replace(/\\text\{([^}]*)\}/g, "$1").replace(/\\frac\{([^}]*)\}\{([^}]*)\}/g, "$1/$2")
    .replace(/\\times/g, "×").replace(/\\cdot/g, "·").replace(/\\%/g, "%").replace(/\\[,;! ]/g, " ").replace(/\n{3,}/g, "\n\n").trim();
export const ms = (v: number | undefined) => (v === undefined ? "–" : v < 1000 ? `${v.toFixed(0)} ms` : `${(v / 1000).toFixed(2)} s`);
export const pct = (v: number | undefined, d = 0) => (v === undefined || Number.isNaN(v) ? "–" : `${(v * 100).toFixed(d)}%`);
