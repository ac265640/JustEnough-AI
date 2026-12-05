import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { gsap } from "gsap";
import { Tape } from "../bits/Scribble";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import live from "./live_examples.json";
import { reduced } from "./bits";

gsap.registerPlugin(ScrollTrigger);

type Ex = { q: string; route: string; accepted: boolean; p: number; tau: number; latency_ms: number; shadow_cost_usd: number; answer: string; replans: number };

// Graph geometry (viewBox 1000 x 560)
const N = {
  req: { x: 70, y: 300, label: "Request", sub: "/v1/chat" },
  plan: { x: 255, y: 300, label: "Planner", sub: "0.09 ms to plan" },
  tool: { x: 500, y: 92, label: "Tools", sub: "calc · dates · DB" },
  small: { x: 500, y: 196, label: "Qwen3 1.7B", sub: "laptop · $0" },
  med: { x: 500, y: 300, label: "Gemma 4 26B", sub: "cloud · medium" },
  strong: { x: 500, y: 404, label: "GPT-OSS 120B", sub: "cloud · strong" },
  rag: { x: 500, y: 508, label: "RAG + 120B + check", sub: "grounded, verified" },
  gate: { x: 745, y: 300, label: "Gate", sub: "p vs τ" },
  out: { x: 925, y: 300, label: "Answer", sub: "certified" },
} as const;
type K = keyof typeof N;
const ROUTE_NODE: Record<string, K> = { T1: "tool", T1d: "tool", T1db: "tool", T2: "small", T2h: "small", T3: "med", T4: "med", T5: "med", T6: "med", T7: "strong", T8: "rag", T11: "rag" };
const ROUTES: K[] = ["tool", "small", "med", "strong", "rag"];

const curve = (a: K, b: K) => {
  const A = N[a], B = N[b];
  const mx = (A.x + B.x) / 2;
  return `M${A.x + 58},${A.y} C${mx},${A.y} ${mx},${B.y} ${B.x - 70},${B.y}`;
};
const edgeId = (a: K, b: K) => `e-${a}-${b}`;

const STEPS = [
  { k: "plan", h: "Plan", p: "A need estimator reads the request: does it need a tool, facts from a knowledge base, real reasoning? The optimizer weighs every route's predicted success against its cost and latency and picks the cheapest one likely to clear your error target." },
  { k: "run", h: "Run", p: "The route runs as a small graph of nodes: a tool, a local model, a cloud model, retrieval, a verifier. Each cloud role is a failover chain across four free providers that ends on a local model." },
  { k: "gate", h: "Gate", p: "A calibrated scorer fuses the route's signals into one probability that the answer is right (AUC 0.867). The gate only certifies answers above a threshold τ, chosen by Learn-then-Test so the error rate among accepted answers stays under α." },
  { k: "repair", h: "Repair", p: "A rejected answer is diagnosed, not just escalated: missing evidence triggers retrieval, an unsupported claim triggers a verifier, and only real difficulty moves up a tier." },
  { k: "learn", h: "Learn", p: "Every outcome feeds a bandit that adjusts the planner's beliefs per route, so when a provider drifts or a model gets worse, traffic shifts on its own." },
];

const fmtCost = (v: number) => (v === 0 ? "$0" : v < 0.0001 ? `$${(v * 1e6).toFixed(0)}µ` : `$${v.toFixed(4)}`);

export function Flow() {
  const root = useRef<HTMLElement>(null);
  const svg = useRef<SVGSVGElement>(null);
  const [step, setStep] = useState(0);
  const [ex, setEx] = useState<Ex | null>(null);
  const [phase, setPhase] = useState<"in" | "plan" | "run" | "gate" | "done">("in");
  const [totals, setTotals] = useState({ n: 0, cost: 0 });
  const examples = (live as Ex[]).filter((e) => e.latency_ms < 7900);

  // scroll: pin the section and walk the five steps
  useLayoutEffect(() => {
    const st = ScrollTrigger.create({
      trigger: root.current!, start: "top top", end: "+=" + (STEPS.length * 70) + "%", pin: true, scrub: false,
      onUpdate: (s) => setStep(Math.min(STEPS.length - 1, Math.floor(s.progress * STEPS.length * 0.999))),
    });
    return () => st.kill();
  }, []);

  // the request loop: each example takes its real route, with its real latency and cost
  useEffect(() => {
    if (!examples.length) return;
    let i = 0, alive = true;
    const pulse = (id: string, dur: number) => new Promise<void>((res) => {
      const path = svg.current?.querySelector<SVGPathElement>(`#${id}`);
      const comet = svg.current?.querySelector<SVGPathElement>(`#${id}-c`);
      if (!path || !comet || reduced()) return res();
      const L = path.getTotalLength();
      gsap.set(comet, { attr: { "stroke-dasharray": `46 ${L + 60}` }, strokeDashoffset: 46, opacity: 1 });
      gsap.to(comet, { strokeDashoffset: -L, duration: dur, ease: "power1.inOut", onComplete: () => { gsap.to(comet, { opacity: 0, duration: 0.2 }); res(); } });
    });
    const wait = (s: number) => new Promise((r) => setTimeout(r, s * 1000));
    const run = async () => {
      while (alive) {
        const e = examples[i % examples.length];
        const node = ROUTE_NODE[e.route] ?? "strong";
        setEx(e); setPhase("in"); await wait(0.9);
        setPhase("plan"); await pulse(edgeId("req", "plan"), 0.5);
        await pulse(edgeId("plan", node), 0.7);
        setPhase("run"); await wait(Math.min(1.6, 0.4 + e.latency_ms / 3000));
        await pulse(edgeId(node, "gate"), 0.6);
        setPhase("gate"); await wait(0.7);
        if (e.accepted) await pulse(edgeId("gate", "out"), 0.45);
        setPhase("done");
        setTotals((t) => ({ n: t.n + 1, cost: t.cost + e.shadow_cost_usd }));
        await wait(2.2);
        i++;
      }
    };
    run();
    return () => { alive = false; };
  }, []);

  const lit = ex ? ROUTE_NODE[ex.route] ?? "strong" : null;
  const focus: Record<string, K[]> = {
    plan: ["req", "plan"], run: ["tool", "small", "med", "strong", "rag"], gate: ["gate"], repair: ["gate", "rag", "strong"], learn: ["out", "plan"],
  };
  const f = focus[STEPS[step].k];
  const edges: [K, K][] = [["req", "plan"], ...ROUTES.map((r) => ["plan", r] as [K, K]), ...ROUTES.map((r) => [r, "gate"] as [K, K]), ["gate", "out"]];

  return (
    <section ref={root} className="flow" id="how" aria-label="How JustEnough works">
      <div className="flow__head">
        <h2 className="flow__title">One request, five moves, under a guarantee.</h2>
      </div>
      <div className="flow__body">
        <ol className="flow__steps">
          {STEPS.map((s, i) => (
            <li key={s.k} className={i === step ? "is-on" : i < step ? "is-past" : ""}>
              <span className="flow__n num">0{i + 1}</span>
              <div><h3>{s.h}</h3><p>{s.p}</p></div>
            </li>
          ))}
        </ol>
        <div className="flow__stage">
          <svg ref={svg} viewBox="0 0 1000 580" className="flow__svg" role="img" aria-label="A request goes to the planner, which sends it to tools, a local model, a medium cloud model, the strong model, or retrieval with a verifier; then a gate checks the answer.">
            <defs>
              <linearGradient id="cometG" x1="0" x2="1"><stop offset="0" stopColor="#6ff0c0" stopOpacity="0" /><stop offset="1" stopColor="#d9fff0" /></linearGradient>
              <filter id="glow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="4" result="b" /><feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge></filter>
            </defs>
            {edges.map(([a, b]) => {
              const on = (a === "plan" && b === lit) || (a === lit && b === "gate") || (a === "req") || (a === "gate" && ex?.accepted);
              return (
                <g key={edgeId(a, b)}>
                  <path id={edgeId(a, b)} d={curve(a, b)} className={`fl-edge ${on ? "is-on" : ""}`} />
                  <path id={`${edgeId(a, b)}-c`} d={curve(a, b)} className="fl-comet" filter="url(#glow)" />
                </g>
              );
            })}
            {/* repair loop: gate back to the routes */}
            <path d="M745,332 C745,560 650,566 585,530" className={`fl-edge fl-repair ${STEPS[step].k === "repair" ? "is-on" : ""}`} />
            <text x="700" y="560" className={`fl-tag ${STEPS[step].k === "repair" ? "is-on" : ""}`}>repair</text>
            {/* learning loop: answer back to the planner */}
            <path d="M925,268 C925,0 255,0 255,268" className={`fl-edge fl-learn ${STEPS[step].k === "learn" ? "is-on" : ""}`} />
            <text x="700" y="44" className={`fl-tag ${STEPS[step].k === "learn" ? "is-on" : ""}`}>feedback → bandit</text>
            {(Object.keys(N) as K[]).map((k) => {
              const n = N[k];
              const active = k === lit && (phase === "run" || phase === "gate" || phase === "done");
              const dim = !f.includes(k) && !(STEPS[step].k === "run" && k === lit);
              const wide = k === "req" || k === "out" ? 120 : 150;
              return (
                <g key={k} className={`fl-node fl-${k} ${active ? "is-active" : ""} ${dim ? "is-dim" : ""} ${k === "gate" && phase === "gate" ? (ex?.accepted ? "is-pass" : "is-hold") : ""}`} transform={`translate(${n.x - wide / 2},${n.y - 30})`}>
                  <rect width={wide} height="60" rx="12" />
                  <text x={wide / 2} y="27" className="fl-l">{n.label}</text>
                  {n.sub && <text x={wide / 2} y="45" className="fl-s">{n.sub}</text>}
                </g>
              );
            })}
          </svg>
          <div className="flow__sticky paper paper--note" aria-hidden="true"><Tape className="tape--top" /><span className="hand-font">real requests, recorded from the gateway. nothing mocked.</span></div>
          <div className="flow__live" aria-live="polite">
            {ex && (
              <>
                <div className={`flow__q ${phase}`}><span className="dot" />{ex.q}</div>
                <div className="flow__res">
                  <span className="chip">{ex.route} · {N[ROUTE_NODE[ex.route] ?? "strong"].label}</span>
                  {phase === "done" || phase === "gate" ? (
                    <>
                      <span className="chip">{(ex.latency_ms / 1000).toFixed(2)} s</span>
                      <span className="chip">{fmtCost(ex.shadow_cost_usd)}</span>
                      <span className={`chip ${ex.accepted ? "ok" : "hold"}`}>p {ex.p.toFixed(2)} {ex.accepted ? "≥" : "<"} τ {ex.tau.toFixed(2)} · {ex.accepted ? "certified" : "held for repair"}</span>
                    </>
                  ) : <span className="chip ghost">planning…</span>}
                </div>
                {phase === "done" && <p className="flow__a">{ex.answer.replace(/[*$\\{}]|\\text|\\frac/g, "").replace(/\s+/g, " ").slice(0, 150)}{ex.answer.length > 150 ? "…" : ""}</p>}
              </>
            )}
            <div className="flow__tally num">Recorded from the live gateway · {totals.n} shown · {fmtCost(totals.cost)} equivalent cost so far</div>
          </div>
        </div>
      </div>
    </section>
  );
}
