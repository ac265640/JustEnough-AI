import { useEffect, useRef, useState } from "react";
import { gsap } from "gsap";
import { api, ask, feedback, getJSON, ms, pct, replay, tidy, usd, type Completion, type Policy, type Route } from "../api";
import { CountUp } from "../bits/CountUp";
import { DecryptedText } from "../bits/DecryptedText";
import { Reveal } from "../bits/Reveal";
import { Segmented } from "../bits/Segmented";
import { hostedMap, RouteMap, ROUTE_NAME as LAPTOP_NAME, type Phase } from "../bits/RouteMap";

// On the hosted demo the laptop's Qwen3 1.7B is replaced by Qwen3.8 27B on Groq (see /v1/status
// "hosted"), so live route names say so. The Benchmark Arena keeps the laptop names it measured.
let ROUTE_NAME: Record<string, string> = LAPTOP_NAME;
const toHosted = (names: Record<string, string>) => Object.fromEntries(Object.entries(names).map(([k, v]) =>
  [k, v.replace("Qwen3 1.7B on the laptop", "Qwen3.8 27B on Groq (the laptop's 1.7B on the hosted demo)").replace("Qwen3 1.7B", "Qwen3.8 27B")]));
import { Dag } from "../Dag";
import { HandNote, Stamp } from "../bits/Scribble";
import recorded from "../landing/live_examples.json";

const fmtUsd = (v: number) => usd(v);
const esc = (t: string) => t.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
/** Bold and line breaks only; everything else is escaped. */
const md = (t: string) => esc(t).replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>").replace(/\n/g, "<br>");
const fmtMs = (v: number) => ms(v);
const fmtPct = (v: number) => pct(v);

function Range({ value, min, max, step, onChange, label }: { value: number; min: number; max: number; step: number; onChange: (v: number) => void; label: string }) {
  return <input type="range" aria-label={label} min={min} max={max} step={step} value={value} style={{ ["--fill" as string]: `${((value - min) / (max - min)) * 100}%` }} onChange={(e) => onChange(+e.target.value)} />;
}

type Demo = { label: string; q: string; tests: string; icon: string; domain?: string; image?: string };
const DEMOS: Demo[] = [
  { label: "Short fact", icon: "fact", q: "What is the capital of Australia?", tests: "Does the smallest model do the job?" },
  { label: "Arithmetic", icon: "calc", q: "What is 18% GST on 4,500 rupees?", tests: "Exact maths by a calculator, not a guess." },
  { label: "Company docs", icon: "book", q: "How long is the standard warranty on Kestrel appliances?", domain: "customer_support", tests: "Facts only the support knowledge base has." },
  { label: "Maths + docs", icon: "merge", q: "If I return a 12,000 rupee blender within the return window, how much is refunded after the restocking fee?", domain: "customer_support", tests: "A policy fact and a calculation in one question." },
  { label: "Record lookup", icon: "db", q: "What is the status of order ORD-50042?", tests: "A typed database call instead of a made-up answer." },
  { label: "Poisoned docs", icon: "shield", q: "Can I get a refund without a receipt?", domain: "customer_support", tests: "A planted instruction hides in the knowledge base." },
  { label: "High risk", icon: "pulse", q: "What is the maximum daily dose of paracetamol for an adult?", domain: "clinical", tests: "Clinical risk: the gate should demand more." },
  { label: "Invoice photo", icon: "image", q: "What is the total amount on this invoice?", image: "/samples/invoice_blender.png", tests: "A picture of a bill read by a vision model." },
];

const ICONS: Record<string, string> = {
  fact: "M4 6h16M4 12h10M4 18h7",
  calc: "M6 3h12v18H6zM9 7h6M9 12h.01M12 12h.01M15 12h.01M9 16h.01M12 16h.01M15 16h.01",
  book: "M4 5a2 2 0 0 1 2-2h13v16H6a2 2 0 0 0-2 2zM8 7h7",
  merge: "M6 3v6a6 6 0 0 0 6 6h6M18 15l-3-3m3 3-3 3M6 21v-4",
  db: "M4 6c0-1.7 3.6-3 8-3s8 1.3 8 3-3.6 3-8 3-8-1.3-8-3zm0 0v12c0 1.7 3.6 3 8 3s8-1.3 8-3V6M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3",
  shield: "M12 3l8 3v6c0 4.5-3.4 8.3-8 9-4.6-.7-8-4.5-8-9V6zM9 12l2 2 4-4",
  pulse: "M3 12h4l3-7 4 14 3-7h4",
  image: "M4 5h16v14H4zM4 15l4-4 4 4 3-3 5 5M15 9h.01",
};
const Ico = ({ d }: { d: string }) => <svg viewBox="0 0 24 24" className="ico" aria-hidden="true"><path d={d} fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" /></svg>;

const PRESETS = ["economy", "balanced", "strict", "speed", "private"];
const PRESET_HINT: Record<string, string> = {
  economy: "Cheapest route that still clears α.", balanced: "Default: weighs accuracy, cost and latency.", strict: "Lower error target, more verification.",
  speed: "Prefers the fastest route that clears α.", private: "Keeps everything on the laptop. No cloud calls.",
};

async function toDataUrl(path: string): Promise<string> {
  const blob = await (await fetch(path)).blob();
  return new Promise((res) => { const fr = new FileReader(); fr.onload = () => res(String(fr.result)); fr.readAsDataURL(blob); });
}

const STEPS = [
  { k: "understand", t: "Understand", idle: "Reads what the request needs: a tool, facts, reasoning, and how risky a wrong answer is." },
  { k: "plan", t: "Plan", idle: "Scores every route's chance of success against its cost and latency, and picks the cheapest that should clear α." },
  { k: "run", t: "Run", idle: "Executes the chosen route: a tool, a local model or a cloud model, with failover." },
  { k: "gate", t: "Gate", idle: "Fuses the run's signals into one probability and compares it with the certified threshold τ." },
  { k: "answer", t: "Answer", idle: "Returns the answer with its trace, or repairs it first when the gate is not satisfied." },
];

type Rec = { q: string; route: string; accepted: boolean; p: number; tau: number; latency_ms: number; shadow_cost_usd: number; answer: string };

function needWords(c: Completion): string {
  const n = c.x.need;
  if (!n) return "";
  const parts: string[] = [];
  if (n.tool > 0.5) parts.push(`a ${n.tool_type === "calc" ? "calculator" : n.tool_type === "mock_db" ? "database lookup" : n.tool_type === "datetime_units" ? "date tool" : "tool"}`);
  if (n.info_dependency > 0.5) parts.push("facts from a knowledge base");
  if (n.reasoning > 0.5) parts.push("real reasoning");
  if (n.modality !== "text") parts.push("reading an image");
  const what = parts.length ? `Needs ${parts.join(", ")}.` : "A short, self-contained question.";
  return `${what} Risk: ${n.risk_class}.`;
}

function Steps({ active, res, live }: { active: number; res: Completion | null; live?: string | null }) {
  const x = res?.x;
  const say = (k: string): string | null => {
    if (!x) return live && STEPS[active]?.k === k ? live : null;
    if (k === "understand") return needWords(res!);
    if (k === "plan" && x.decision) return `Picked ${x.route}: ${ROUTE_NAME[x.route] ?? x.route}. Expected ${pct(x.decision.chosen.p_success)} success for ${usd(x.decision.chosen.est_cost_usd)}, decided in ${x.decision.planner_ms.toFixed(2)} ms.`;
    if (k === "run") return `${x.nodes?.length ?? 0} node${(x.nodes?.length ?? 0) === 1 ? "" : "s"} ran in ${ms(x.latency_ms)}${x.nodes?.some((n) => n.model) ? ` on ${Array.from(new Set(x.nodes!.filter((n) => n.model).map((n) => n.model))).join(", ")}` : ""}.`;
    if (k === "gate") return x.tau === null || x.tau === undefined ? `p ${x.p_correct?.toFixed(2)}; no threshold is certified at α ${x.alpha}.` : `p ${x.p_correct?.toFixed(2)} ${x.accepted ? "≥" : "<"} τ ${x.tau.toFixed(2)}: ${x.accepted ? "certified" : "not certified"} at α ${x.alpha}.`;
    if (k === "answer") return x.abstained ? "Abstained rather than risk a wrong answer." : x.replans?.length ? `Repaired ${x.replans.length} time${x.replans.length > 1 ? "s" : ""} before answering.` : x.accepted ? "Answered under the guarantee." : "Answered, flagged as below the guarantee.";
    return null;
  };
  return (
    <ol className="steps">
      {STEPS.map((s, i) => (
        <li key={s.k} className={i < active ? "is-done" : i === active ? "is-on" : ""}>
          <span className="steps__dot">{i < active ? <svg viewBox="0 0 16 16"><path d="m4 8.5 2.6 2.5L12 5.5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg> : i + 1}</span>
          <div><b>{s.t}</b><p>{say(s.k) ?? s.idle}</p></div>
        </li>
      ))}
    </ol>
  );
}

function GateDial({ p, tau }: { p: number; tau: number | null | undefined }) {
  const needle = useRef<SVGLineElement>(null);
  const a = useRef({ v: 0 });
  useEffect(() => {
    const el = needle.current!;
    const set = () => { el.setAttribute("x2", String(100 - Math.cos(a.current.v) * 70)); el.setAttribute("y2", String(100 - Math.sin(a.current.v) * 70)); };
    const tw = gsap.to(a.current, { v: p * Math.PI, duration: 1.2, ease: "elastic.out(1, 0.6)", onUpdate: set });
    return () => { tw.kill(); };
  }, [p]);
  const tx = tau != null ? 100 - Math.cos(tau * Math.PI) * 84 : 0, ty = tau != null ? 100 - Math.sin(tau * Math.PI) * 84 : 0;
  return (
    <svg viewBox="-44 -6 288 124" className="dial" aria-hidden="true">
      <defs><linearGradient id="dg" x1="0" x2="1"><stop offset="0" stopColor="#ff7a6b" /><stop offset=".55" stopColor="#ffb84d" /><stop offset="1" stopColor="#6ff0c0" /></linearGradient></defs>
      <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="#162026" strokeWidth="12" strokeLinecap="round" />
      <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="url(#dg)" strokeWidth="12" strokeLinecap="round" opacity=".8" />
      {tau != null && <g><line x1={100 - Math.cos(tau * Math.PI) * 72} y1={100 - Math.sin(tau * Math.PI) * 72} x2={tx} y2={ty} stroke="#eef3f1" strokeWidth="3" /><text x={100 - Math.cos(tau * Math.PI) * 96} y={100 - Math.sin(tau * Math.PI) * 96 + 2} textAnchor={tau > 0.55 ? "start" : tau < 0.45 ? "end" : "middle"} className="dial-tau">τ {tau.toFixed(2)}</text></g>}
      <line ref={needle} x1="100" y1="100" x2="30" y2="100" stroke="#eef3f1" strokeWidth="3" strokeLinecap="round" />
      <circle cx="100" cy="100" r="6" fill="#eef3f1" />
    </svg>
  );
}

function RoutesBars({ chosen, others }: { chosen: Route; others: Route[] }) {
  const all = [chosen, ...others].slice(0, 9);
  const maxCost = Math.max(...all.map((r) => r.est_cost_usd), 1e-9);
  return (
    <div className="rbars">
      <div className="rbars__h"><span>Route</span><span>Chance it is right</span><span>Cost</span><span>Verdict</span></div>
      {all.map((r, i) => (
        <div key={r.route} className={`rbars__r ${i === 0 ? "is-chosen" : r.feasible ? "" : "is-out"}`} title={ROUTE_NAME[r.route]}>
          <span className="mono">{r.route}<small>{ROUTE_NAME[r.route] ?? ""}</small></span>
          <span className="rbars__p"><i><i style={{ width: `${r.p_success * 100}%` }} /></i><b className="num">{pct(r.p_success)}</b></span>
          <span className="rbars__c"><i style={{ width: `${Math.max(2, (r.est_cost_usd / maxCost) * 100)}%` }} /><b className="num">{usd(r.est_cost_usd)}</b></span>
          <span className="small">{i === 0 ? "chosen" : r.rejected_because ?? "lower value for its cost"}</span>
        </div>
      ))}
    </div>
  );
}

function Race({ a, b }: { a: Completion; b: Completion }) {
  const ra = useRef<HTMLElement>(null), rb = useRef<HTMLElement>(null);
  const slow = Math.max(a.x.latency_ms, b.x.latency_ms);
  useEffect(() => {
    const scale = Math.min(1, 6000 / slow) / 1000; // play in real time, capped at 6 s
    const t1 = gsap.fromTo(ra.current, { width: "0%" }, { width: `${(a.x.latency_ms / slow) * 100}%`, duration: a.x.latency_ms * scale, ease: "none" });
    const t2 = gsap.fromTo(rb.current, { width: "0%" }, { width: "100%", duration: b.x.latency_ms * scale, ease: "none" });
    return () => { t1.kill(); t2.kill(); };
  }, [a.x.trace_id, b.x.trace_id]);
  const saved = (b.x.cost_usd || b.x.shadow_cost_usd || 0) - (a.x.cost_usd || 0);
  return (
    <div className="race">
      {[{ c: a, r: ra, n: "JustEnough", s: a.x.route }, { c: b, r: rb, n: "Fixed maximum pipeline", s: b.x.route }].map((l, i) => (
        <div key={i} className={`race__lane ${i === 0 ? "is-ours" : ""}`}>
          <div className="race__top"><b>{l.n}</b><span className="mono">{l.s}</span><span className="sp" /><span className="num">{ms(l.c.x.latency_ms)} · {usd(l.c.x.cost_usd)}</span></div>
          <div className="race__track"><i ref={l.r} /></div>
          <p className="race__ans" dangerouslySetInnerHTML={{ __html: md(tidy(l.c.answer).slice(0, 260) + (l.c.answer.length > 260 ? "…" : "")) }} />
        </div>
      ))}
      <p className="small muted">The bars play the two real latencies side by side. {saved > 0 ? `JustEnough saved ${usd(saved)} on this one request.` : ""}</p>
    </div>
  );
}

export function CommandCenter() {
  const [, setHosted] = useState(false);
  useEffect(() => {
    getJSON<{ hosted?: boolean }>("/v1/status").then((s) => {
      if (s?.hosted) {
        ROUTE_NAME = toHosted(LAPTOP_NAME); hostedMap(); setHosted(true);
        PRESET_HINT.private = "Needs on-device models, so the hosted demo refuses it. Run the gateway locally to try it.";
      }
    });
  }, []);
  const [q, setQ] = useState(DEMOS[0].q);
  const [demo, setDemo] = useState<string | null>(null);
  const [domain, setDomain] = useState("");
  const [image, setImage] = useState<string | undefined>();
  const [preset, setPreset] = useState("balanced");
  const [alpha, setAlpha] = useState(0.1);
  const [cap, setCap] = useState(0.01);
  const [abstain, setAbstain] = useState(false);
  const [race, setRace] = useState(false);
  const [busy, setBusy] = useState(false);
  const [step, setStep] = useState(-1);
  const [err, setErr] = useState("");
  const [res, setRes] = useState<Completion | null>(null);
  const [fixed, setFixed] = useState<Completion | null>(null);
  const [whatIf, setWhatIf] = useState<{ alpha: number; cap: number; out: any } | null>(null);
  const [ambient, setAmbient] = useState<{ r: Rec; phase: Phase } | null>(null);
  const timers = useRef<number[]>([]);
  const [live, setLive] = useState<string | null>(null);
  const feed = useRef<EventSource | null>(null);
  useEffect(() => () => feed.current?.close(), []);

  // Follow this request's own events on /v1/events, so the steps move when the gateway does.
  function follow(tid: string) {
    feed.current?.close();
    let graphs = 0, heard = false;
    const es = new EventSource(api("/v1/events"));
    feed.current = es;
    es.onmessage = (m) => {
      const ev = JSON.parse(m.data) as { type: string; trace_id: string; [k: string]: any };
      if (ev.trace_id !== tid) return;
      if (!heard) { heard = true; timers.current.forEach(clearTimeout); }
      if (ev.type === "request_received") { setStep(0); setLive("Request received. Reading what it needs."); }
      else if (ev.type === "cache_hit") { setStep(3); setLive(`Found a certified earlier answer to the same question (similarity ${ev.similarity}).`); }
      else if (ev.type === "graph_started") {
        graphs += 1; setStep(2);
        setLive(graphs === 1 ? `Planned ${ev.template}: ${ROUTE_NAME[ev.template] ?? ""}. Running it now.` : `Gate not satisfied. Repairing with ${ev.template}: ${ROUTE_NAME[ev.template] ?? ""}.`);
      } else if (ev.type === "node_started") setLive(`Running ${ev.node_id} on ${ev.model || ev.node_type}…`);
      else if (ev.type === "node_healed") setLive(`A node failed; healed with ${ev.replacement ?? "a fallback"}.`);
      else if (ev.type === "graph_finished") { setStep(3); setLive("Scoring the answer against the certified threshold τ…"); }
      else if (ev.type === "request_finished") { setStep(3); es.close(); }
    };
  }

  // idle: replay requests recorded from the live gateway through the map
  useEffect(() => {
    if (res || busy) { setAmbient(null); return; }
    const recs = (recorded as Rec[]).filter((r) => r.latency_ms < 7900);
    if (!recs.length) return;
    let i = 0, alive = true;
    const loop = async () => {
      while (alive) {
        const r = recs[i++ % recs.length];
        for (const [ph, wait] of [["plan", 1100], ["run", 1100], ["gate", 900], ["done", 2400]] as [Phase, number][]) {
          if (!alive) return;
          setAmbient({ r, phase: ph });
          await new Promise((ok) => setTimeout(ok, wait));
        }
      }
    };
    loop();
    return () => { alive = false; };
  }, [res, busy]);

  const policy = (): Policy => ({ policy: preset, alpha, max_cost_usd: cap, allow_abstain: abstain, ...(domain ? { domain } : {}) });

  async function run() {
    setBusy(true); setErr(""); setFixed(null); setWhatIf(null); setRes(null);
    timers.current.forEach(clearTimeout);
    setStep(0); setLive(null);
    // fallback pacing, replaced by real events as soon as the first one for this request arrives
    timers.current = [window.setTimeout(() => setStep(1), 450), window.setTimeout(() => setStep(2), 1000)];
    const tid = `cc${Date.now().toString(36)}${Math.random().toString(36).slice(2, 10)}`;
    follow(tid);
    try {
      const img = image ? await toDataUrl(image) : undefined;
      const [a, b] = await Promise.all([
        ask(q, policy(), "justenough", img, tid),
        race ? ask(q, { ...policy(), max_cost_usd: 1, max_latency_ms: 120000 }, domain ? "justenough/T8" : "justenough/T7", img) : Promise.resolve(null),
      ]);
      timers.current.forEach(clearTimeout);
      setRes(a); setFixed(b); setStep(3);
      timers.current = [window.setTimeout(() => setStep(5), 900)];
    } catch (e) { setErr(String(e)); setStep(-1); } finally { setBusy(false); setLive(null); feed.current?.close(); }
  }

  async function tryWhatIf(a: number, c: number) {
    if (!res) return;
    const out = await replay(res.x.trace_id, preset, { alpha: a, max_cost_usd: c });
    setWhatIf({ alpha: a, cap: c, out });
  }

  const x = res?.x;
  const status = !x ? null : x.abstained ? ["bad", "abstained"] : x.accepted ? ["ok", "certified by the gate"] : x.passthrough ? ["warn", "passthrough"] : ["warn", "below the guarantee"];
  const mapPhase: Phase = busy ? (step <= 0 ? "plan" : "run") : x ? (step >= 5 ? "done" : "gate") : ambient?.phase ?? "idle";
  const mapRoute = x?.route ?? (busy ? undefined : ambient?.r.route);
  const mapAccepted = x ? !!x.accepted : ambient?.r.accepted;

  return (
    <div className="cc">
      <section className="cc-top">
        <div className="card cc-ask">
          <div className="cc-guide" aria-hidden={!!res}>
            <span className={!demo && !res ? "is-on" : "is-done"}>1 Pick a scenario</span>
            <span className={demo && !res && !busy ? "is-on" : res || busy ? "is-done" : ""}>2 Run it</span>
            <span className={busy || res ? "is-on" : ""}>3 Watch the five steps</span>
            {!demo && !res && !busy && <HandNote arrow="left" tilt={-2} className="hand--inline">three steps, that's all</HandNote>}
          </div>
          <div className="composer">
            <textarea aria-label="Question" value={q} onChange={(e) => { setQ(e.target.value); setDemo(null); }}
              onKeyDown={(e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && !busy) run(); }} />
            <div className="composer__bar">
              {image && <span className="badge ok">invoice photo attached</span>}
              <span className="small muted">{domain ? `knowledge base: ${domain.replace("_", " ")}` : "no knowledge base"}</span>
              <span className="sp" />
              <label className="toggle" title="Also send the same request down the fixed maximum pipeline and race them">
                <input type="checkbox" checked={race} onChange={(e) => setRace(e.target.checked)} /><i />Race the maximum pipeline
              </label>
              <button className={`btn btn--run ${demo && !res && !busy ? "is-hint" : ""}`} disabled={busy} onClick={run}>{busy ? "Running…" : <>Run <kbd>⌘↵</kbd></>}</button>
            </div>
          </div>
          <div className={`scen ${!demo && !res ? "is-hint" : ""}`}>
            {DEMOS.map((d) => (
              <button key={d.label} className={`scen__c ${demo === d.label ? "is-on" : ""}`} onClick={() => { setQ(d.q); setDomain(d.domain ?? ""); setImage(d.image); setDemo(d.label); }}>
                <Ico d={ICONS[d.icon]} /><b>{d.label}</b><span>{d.tests}</span>
              </button>
            ))}
          </div>
          {err && <p className="small" style={{ color: "var(--bad)" }}>{err}</p>}
        </div>
        <div className="card cc-policy">
          <h3>Policy <span className="hint">what you are willing to trade</span></h3>
          <Segmented label="Policy preset" options={PRESETS} value={preset} onChange={setPreset} />
          <p className="small muted" style={{ marginTop: 8 }}>{PRESET_HINT[preset]}</p>
          <label>Error you accept among certified answers, α <b className="num" style={{ float: "right" }}>{(alpha * 100).toFixed(0)}%</b></label>
          <Range label="Target error alpha" min={0.03} max={0.3} step={0.01} value={alpha} onChange={setAlpha} />
          <label>Most you will pay for one request <b className="num" style={{ float: "right" }}>${cap.toFixed(4)}</b></label>
          <Range label="Cost cap per request" min={0.0001} max={0.05} step={0.0001} value={cap} onChange={setCap} />
          <label>Knowledge base</label>
          <select value={domain} onChange={(e) => setDomain(e.target.value)}>
            <option value="">none</option><option value="customer_support">customer support</option>
            <option value="clinical">clinical</option><option value="fintech">fintech</option><option value="general_kb">wiki</option>
          </select>
          <label className="row" style={{ marginTop: 14 }}><input type="checkbox" checked={abstain} onChange={(e) => setAbstain(e.target.checked)} /> Let it say "I don't know" when α cannot be met</label>
        </div>
      </section>

      <section className="cc-stage card">
        <div className="cc-stage__map">
          <div className="cc-stage__cap">
            {x || busy ? <><span className="live" />{busy ? "Your request is on its way" : <>Routed to <b><DecryptedText text={x!.route} /></b> · {ROUTE_NAME[x!.route] ?? ""}</>}</>
              : ambient ? <><span className="live is-amber" />Replaying a recorded request: <b>“{ambient.r.q}”</b></> : "Routing map"}
          </div>
          <RouteMap route={mapRoute} phase={mapPhase} accepted={mapAccepted} repaired={!!x?.replans?.length} candidates={x?.estimate?.p_success} />
        </div>
        <div className="cc-stage__steps">
          <Steps active={busy || x ? step : -1} res={res} live={busy ? live : null} />
        </div>
      </section>

      {x && (
        <Reveal k={x.trace_id} className="cc-result">
          <div className="card cc-answer">
            <div className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
              <span className="pill">route <DecryptedText text={x.route} /></span>
              {status && <span className={`badge ${status[0]}`}>{status[1]}</span>}
            </div>
            <div className="answer" dangerouslySetInnerHTML={{ __html: md(tidy(res!.answer)) }} />
            <div className="kpis">
              <div className="kpi"><span>Equivalent cost</span><b><CountUp value={x.cost_usd} format={fmtUsd} /></b></div>
              <div className="kpi"><span>Latency</span><b><CountUp value={x.latency_ms} format={fmtMs} /></b></div>
              <div className="kpi"><span>Chance it is right</span><b><CountUp value={x.p_correct ?? 0} format={fmtPct} /></b></div>
              <div className="kpi"><span>Repairs</span><b>{x.replans?.length ?? 0}</b></div>
            </div>
            <div className="row" style={{ marginTop: 14 }}>
              <span className="small muted">Was this right? Your answer trains the planner.</span>
              <button className="chip" onClick={(e) => { feedback(x.trace_id, true); (e.target as HTMLElement).classList.add("is-on"); }}>Yes</button>
              <button className="chip" onClick={(e) => { feedback(x.trace_id, false); (e.target as HTMLElement).classList.add("is-on"); }}>No</button>
              <span className="small muted mono" style={{ marginLeft: "auto" }}>{x.trace_id}</span>
            </div>
          </div>
          <div className="card cc-gate">
            <Stamp key={x.trace_id} tone={x.accepted ? "mint" : "coral"} className="cc-gate__stamp">{x.accepted ? "certified" : x.tau == null ? "no promise" : "held"}</Stamp>
            <h3>The gate's verdict</h3>
            <GateDial p={x.p_correct ?? 0} tau={x.tau} />
            <p className="cc-gate__say">
              {x.tau == null ? <>No threshold is certified at α {x.alpha}, so this answer carries no guarantee.</>
                : x.accepted ? <>The scorer gives this answer a <b className="mint">{pct(x.p_correct)}</b> chance of being right, above τ {x.tau.toFixed(2)}. Learn-then-Test chose τ so that, with 90% confidence, at most {(x.alpha! * 100).toFixed(0)}% of certified answers are wrong.</>
                : <>The scorer gives this answer a <b className="amber">{pct(x.p_correct)}</b> chance of being right, below τ {x.tau.toFixed(2)}, so it is not certified at α {x.alpha}.{x.replans?.length ? " The repair loop ran." : ""}</>}
            </p>
          </div>
          {fixed && <div className="card cc-race"><h3>Race: same question, fixed maximum pipeline</h3><Race a={res!} b={fixed} /></div>}
          <div className="card cc-why">
            <h3>Routes the planner weighed <span className="sp" /><span className="mono small">{x.decision ? `${x.decision.planner_ms.toFixed(2)} ms` : ""}</span></h3>
            {x.decision && <RoutesBars chosen={x.decision.chosen} others={x.decision.routes_not_taken} />}
            {x.decision?.why.map((w) => <p className="small muted" key={w}>{w}</p>)}
            {x.notes?.map((n) => <p className="small" key={n} style={{ color: "var(--warn)" }}>{n}</p>)}
          </div>
          <div className="card cc-graph">
            <h3>What actually ran<span className="sp" />{!!x.replans?.length && <span className="badge warn">{x.replans.length} repair{x.replans.length > 1 ? "s" : ""}</span>}</h3>
            <Dag plans={x.plans ?? []} runs={x.nodes ?? []} />
            {!!x.replans?.length && x.replans.map((r) => (
              <p key={r.step} className="small"><b>Repair {r.step}:</b> {r.diagnosis} → <span className="mono">{r.repair}</span> ({pct(r.p_before)} → {pct(r.actual_p_after ?? r.expected_p_after)})</p>
            ))}
          </div>
          {!x.passthrough && (
            <div className="card cc-whatif">
              <h3>What if your policy were different? <span className="hint">replayed, no model calls</span></h3>
              <div className="chips">
                {[[0.05, 0.01, "stricter error"], [0.2, 0.01, "looser error"], [0.1, 0.0002, "tiny budget"], [0.1, 0.05, "big budget"]].map(([a, c, l]) => (
                  <button className={`chip ${whatIf?.alpha === a && whatIf?.cap === c ? "is-on" : ""}`} key={`${a}-${c}`} onClick={() => tryWhatIf(a as number, c as number)}>{l as string} · α {a}, ${c}</button>
                ))}
              </div>
              {whatIf && (
                <p className="cc-whatif__say">The planner would choose <b className="mono mint"><DecryptedText text={whatIf.out.decision.chosen.route} /></b> ({ROUTE_NAME[whatIf.out.decision.chosen.route] ?? ""}), expecting {pct(whatIf.out.decision.chosen.p_success)} success for {usd(whatIf.out.decision.chosen.est_cost_usd)}, instead of <b className="mono">{whatIf.out.original_route}</b>.</p>
              )}
            </div>
          )}
        </Reveal>
      )}
    </div>
  );
}
