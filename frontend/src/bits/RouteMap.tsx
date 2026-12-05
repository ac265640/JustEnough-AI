import { useEffect, useRef } from "react";
import { gsap } from "gsap";

// The landing page's routing graph, as a component the console drives:
// a request enters, the planner picks a route, the route runs, the gate decides.
export type Phase = "idle" | "plan" | "run" | "gate" | "done";

const N = {
  req: { x: 70, y: 300, label: "Request", sub: "/v1/chat" },
  plan: { x: 255, y: 300, label: "Planner", sub: "scores routes" },
  tool: { x: 500, y: 92, label: "Tools", sub: "calc · dates · DB" },
  small: { x: 500, y: 196, label: "Qwen3 1.7B", sub: "laptop · $0" },
  med: { x: 500, y: 300, label: "Gemma 4 26B", sub: "cloud · medium" },
  strong: { x: 500, y: 404, label: "GPT-OSS 120B", sub: "cloud · strong" },
  rag: { x: 500, y: 508, label: "RAG + 120B + check", sub: "grounded, verified" },
  gate: { x: 745, y: 300, label: "Gate", sub: "p vs τ" },
  out: { x: 925, y: 300, label: "Answer", sub: "" },
} as const;
export type K = keyof typeof N;
/** The hosted demo has no laptop: relabel the small-model node. */
export function hostedMap() {
  Object.assign(N.small as { label: string; sub: string }, { label: "Qwen3.8 27B", sub: "Groq · stands in for the laptop" });
}
export const ROUTE_NODE: Record<string, K> = { T0: "tool", T1: "tool", T1d: "tool", T1db: "tool", T2: "small", T2h: "small", T3: "med", T4: "med", T5: "med", T6: "med", T7: "strong", T8: "rag", T11: "rag" };
export const ROUTE_NAME: Record<string, string> = {
  T0: "answer cache", T1: "calculator, phrased by Qwen3 1.7B", T1d: "date tool, phrased by Qwen3 1.7B", T1db: "database call, phrased by Qwen3 1.7B",
  T2: "Qwen3 1.7B on the laptop", T2h: "Qwen3 1.7B with retrieval on standby", T3: "Gemma 4 26B", T4: "retrieval, then Gemma 4 26B",
  T5: "Gemma 4 26B with thinking", T6: "Gemma 4 26B, self-consistency", T7: "GPT-OSS 120B", T8: "retrieval, GPT-OSS 120B, then a verifier", T11: "calculator and retrieval, merged by GPT-OSS 120B",
};
const ROUTES: K[] = ["tool", "small", "med", "strong", "rag"];
const curve = (a: K, b: K) => {
  const A = N[a], B = N[b], mx = (A.x + B.x) / 2;
  return `M${A.x + 58},${A.y} C${mx},${A.y} ${mx},${B.y} ${B.x - 70},${B.y}`;
};
const id = (a: K, b: K) => `rm-${a}-${b}`;
const EDGES: [K, K][] = [["req", "plan"], ...ROUTES.map((r) => ["plan", r] as [K, K]), ...ROUTES.map((r) => [r, "gate"] as [K, K]), ["gate", "out"]];

export function RouteMap({ route, phase, accepted, repaired, candidates }: { route?: string; phase: Phase; accepted?: boolean; repaired?: boolean; candidates?: Record<string, number> }) {
  const svg = useRef<SVGSVGElement>(null);
  const lit = route ? ROUTE_NODE[route] ?? "strong" : null;

  const pulse = (e: string, dur: number, delay = 0) => {
    const comet = svg.current?.querySelector<SVGPathElement>(`#${e}-c`);
    const path = svg.current?.querySelector<SVGPathElement>(`#${e}`);
    if (!comet || !path || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const L = path.getTotalLength();
    gsap.fromTo(comet, { attr: { "stroke-dasharray": `46 ${L + 60}` }, strokeDashoffset: 46, opacity: 1 },
      { strokeDashoffset: -L, duration: dur, delay, ease: "power1.inOut", onComplete: () => { gsap.to(comet, { opacity: 0, duration: 0.2 }); } });
  };

  useEffect(() => {
    if (phase === "plan") { pulse(id("req", "plan"), 0.5); ROUTES.forEach((r, i) => pulse(id("plan", r), 0.8, 0.45 + i * 0.06)); }
    if (phase === "run" && lit) pulse(id("plan", lit), 0.6);
    if (phase === "gate" && lit) pulse(id(lit, "gate"), 0.6);
    if (phase === "done" && accepted) pulse(id("gate", "out"), 0.45);
  }, [phase, lit, accepted]);

  return (
    <svg ref={svg} viewBox="0 0 1000 580" className="rmap" role="img" aria-label={route ? `Request routed to ${ROUTE_NAME[route] ?? route}` : "Routing map"}>
      <defs>
        <linearGradient id="rmComet" x1="0" x2="1"><stop offset="0" stopColor="#6ff0c0" stopOpacity="0" /><stop offset="1" stopColor="#d9fff0" /></linearGradient>
        <filter id="rmGlow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="4" result="b" /><feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge></filter>
      </defs>
      {EDGES.map(([a, b]) => {
        const on = phase !== "idle" && ((a === "req") || (a === "plan" && (b === lit || phase === "plan")) || (a === lit && b === "gate" && (phase === "gate" || phase === "done")) || (a === "gate" && phase === "done" && accepted));
        return (
          <g key={id(a, b)}>
            <path id={id(a, b)} d={curve(a, b)} className={`rm-edge ${on ? "is-on" : ""}`} />
            <path id={`${id(a, b)}-c`} d={curve(a, b)} className="rm-comet" filter="url(#rmGlow)" />
          </g>
        );
      })}
      <path d="M745,332 C745,560 650,566 585,530" className={`rm-edge rm-repair ${repaired ? "is-on" : ""}`} />
      <text x="700" y="560" className={`rm-tag ${repaired ? "is-on" : ""}`}>repair</text>
      {(Object.keys(N) as K[]).map((k) => {
        const n = N[k];
        const active = k === lit && (phase === "run" || phase === "gate" || phase === "done");
        const w = k === "req" || k === "out" ? 120 : 150;
        const gateCls = k === "gate" && (phase === "done" || phase === "gate") && accepted !== undefined ? (accepted ? "is-pass" : "is-hold") : "";
        const cand = candidates && ROUTES.includes(k) ? Math.max(...Object.entries(candidates).filter(([r]) => ROUTE_NODE[r] === k).map(([, p]) => p), -1) : -1;
        return (
          <g key={k} className={`rm-node rm-${k} ${active ? "is-active" : ""} ${gateCls} ${lit && ROUTES.includes(k) && k !== lit && phase !== "plan" && phase !== "idle" ? "is-dim" : ""}`} transform={`translate(${n.x - w / 2},${n.y - 30})`}>
            <rect width={w} height="60" rx="12" />
            <text x={w / 2} y="27" className="rm-l">{n.label}</text>
            <text x={w / 2} y="45" className="rm-s">{cand >= 0 && phase !== "idle" ? `p ${cand.toFixed(2)}` : k === "out" ? (phase === "done" ? (accepted ? "certified" : "held") : "") : n.sub}</text>
          </g>
        );
      })}
    </svg>
  );
}
