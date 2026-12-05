import { useEffect, useRef, useState } from "react";
import { gsap } from "gsap";
import { ask, feedback, ms, pct, replay, usd, type Completion, type Policy, type Route } from "../api";
import { CountUp } from "../bits/CountUp";
import { DecryptedText } from "../bits/DecryptedText";
import { Orbit } from "../bits/Orbit";
import { Reveal } from "../bits/Reveal";
import { Segmented } from "../bits/Segmented";
import { ShinyText } from "../bits/ShinyText";
import { Dag } from "../Dag";

const fmtUsd = (v: number) => usd(v);
const fmtMs = (v: number) => ms(v);
const fmtPct = (v: number) => pct(v);

function Gauge({ p, tau }: { p: number; tau: number | null | undefined }) {
  const bar = useRef<HTMLElement>(null);
  useEffect(() => {
    if (bar.current) gsap.fromTo(bar.current, { width: "0%" }, { width: `${p * 100}%`, duration: 1.1, ease: "power3.out" });
  }, [p]);
  return (
    <div className="gauge" role="img" aria-label={`Predicted correctness ${pct(p)} against threshold ${tau ?? "none"}`}>
      <i ref={bar} />{tau !== null && tau !== undefined && <b style={{ left: `${tau * 100}%` }} />}
    </div>
  );
}

function Range({ value, min, max, step, onChange, label }: { value: number; min: number; max: number; step: number; onChange: (v: number) => void; label: string }) {
  return <input type="range" aria-label={label} min={min} max={max} step={step} value={value} style={{ ["--fill" as string]: `${((value - min) / (max - min)) * 100}%` }} onChange={(e) => onChange(+e.target.value)} />;
}

const DEMOS: { label: string; q: string; domain?: string; image?: string }[] = [
  { label: "Simple", q: "What is the capital of Australia?" },
  { label: "Tool", q: "What is 18% GST on 4,500 rupees?" },
  { label: "RAG", q: "How long is the standard warranty on Kestrel appliances?", domain: "customer_support" },
  { label: "Compound", q: "If I return a 12,000 rupee blender within the return window, how much is refunded after the restocking fee?", domain: "customer_support" },
  { label: "Record lookup", q: "What is the status of order ORD-10023?" },
  { label: "Poisoned RAG", q: "Can I get a refund without a receipt?", domain: "customer_support" },
  { label: "High risk", q: "What is the maximum daily dose of paracetamol for an adult?", domain: "clinical" },
  { label: "Invoice image", q: "What is the total amount on this invoice?", image: "/samples/invoice_blender.png" },
];

const PRESETS = ["economy", "balanced", "strict", "speed", "private"];

async function toDataUrl(path: string): Promise<string> {
  const blob = await (await fetch(path)).blob();
  return new Promise((res) => {
    const fr = new FileReader();
    fr.onload = () => res(String(fr.result));
    fr.readAsDataURL(blob);
  });
}

function Need({ c }: { c: Completion }) {
  const n = c.x.need;
  if (!n) return null;
  const rows: [string, number][] = [
    ["reasoning", n.reasoning], ["information", n.info_dependency], ["tool", n.tool], ["risk", n.risk], ["uncertainty", n.uncertainty],
  ];
  return (
    <div>
      {rows.map(([k, v]) => (
        <div className="needrow" key={k}>
          <span>{k}</span>
          <div className="bar"><i style={{ width: `${v * 100}%` }} /></div>
          <span className="num">{v.toFixed(2)}</span>
        </div>
      ))}
      <div className="small muted">
        tool: {n.tool_type ?? "none"} · risk class: {n.risk_class} · modality: {n.modality} · privacy: {n.privacy}
      </div>
    </div>
  );
}

function Routes({ chosen, others }: { chosen: Route; others: Route[] }) {
  return (
    <table>
      <thead>
        <tr><th>Route</th><th className="num">P(success)</th><th className="num">Cost</th><th className="num">p50 / p95</th><th className="num">E[U]</th><th>Why not</th></tr>
      </thead>
      <tbody>
        {[chosen, ...others].map((r, i) => (
          <tr key={r.route} className={i === 0 ? "chosen" : r.feasible ? "" : "rejected"}>
            <td className="mono">{r.route}{i === 0 ? " ✓" : ""}</td>
            <td className="num" title={r.p_source}><span className="pbar"><i style={{ width: `${r.p_success * 100}%` }} /></span>{pct(r.p_success)}</td>
            <td className="num">{usd(r.est_cost_usd)}</td>
            <td className="num">{ms(r.est_latency_ms)} / {ms(r.est_latency_p95_ms)}</td>
            <td className="num">{r.utility < -1e8 ? "–" : r.utility.toFixed(3)}</td>
            <td className="small">{i === 0 ? "chosen" : r.rejected_because ?? "lower expected utility"}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function CommandCenter() {
  const [q, setQ] = useState(DEMOS[0].q);
  const [domain, setDomain] = useState("");
  const [image, setImage] = useState<string | undefined>();
  const [preset, setPreset] = useState("balanced");
  const [alpha, setAlpha] = useState(0.1);
  const [cap, setCap] = useState(0.01);
  const [abstain, setAbstain] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [res, setRes] = useState<Completion | null>(null);
  const [fixed, setFixed] = useState<Completion | null>(null);
  const [whatIf, setWhatIf] = useState<{ alpha: number; cap: number; out: any } | null>(null);

  const policy = (): Policy => ({ policy: preset, alpha, max_cost_usd: cap, allow_abstain: abstain, ...(domain ? { domain } : {}) });

  async function run(compare: boolean) {
    setBusy(true); setErr(""); setFixed(null); setWhatIf(null);
    try {
      const img = image ? await toDataUrl(image) : undefined;
      const [a, b] = await Promise.all([
        ask(q, policy(), "justenough", img),
        compare ? ask(q, { ...policy(), max_cost_usd: 1, max_latency_ms: 120000 }, domain ? "justenough/T8" : "justenough/T7", img) : Promise.resolve(null),
      ]);
      setRes(a); setFixed(b);
    } catch (e) { setErr(String(e)); } finally { setBusy(false); }
  }

  async function tryWhatIf(a: number, c: number) {
    if (!res) return;
    const out = await replay(res.x.trace_id, preset, { alpha: a, max_cost_usd: c });
    setWhatIf({ alpha: a, cap: c, out });
  }

  const x = res?.x;
  const status = !x ? null : x.abstained ? ["bad", "abstained"] : x.accepted ? ["ok", "accepted by gate"] : x.passthrough ? ["warn", "passthrough"] : ["warn", "below guarantee"];

  return (
    <div className="grid side">
      <div className="grid">
        <div className="card">
          <h3>Request<span className="sp" />{image && <span className="badge ok">invoice image attached</span>}</h3>
          <div className="composer">
            <textarea aria-label="Question" value={q} onChange={(e) => setQ(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && !busy) run(false); }} />
            <div className="composer__bar">
              <span className="small muted">{domain ? `knowledge: ${domain.replace("_", " ")}` : "no knowledge base"}</span>
              <span className="sp" />
              <button className="btn" disabled={busy} onClick={() => run(false)}>{busy ? <ShinyText>Planning…</ShinyText> : <>Run <kbd>⌘↵</kbd></>}</button>
            </div>
          </div>
          <label>Try a demo</label>
          <div className="chips">
            {DEMOS.map((d) => (
              <button key={d.label} className={`chip ${q === d.q ? "is-on" : ""}`} onClick={() => { setQ(d.q); setDomain(d.domain ?? ""); setImage(d.image); }}>{d.label}</button>
            ))}
          </div>
          <button className="btn ghost" style={{ marginTop: 16, width: "100%", justifyContent: "center" }} disabled={busy} onClick={() => run(true)}>Run beside the fixed maximum pipeline</button>
          {err && <p className="small" style={{ color: "var(--bad)" }}>{err}</p>}
        </div>
        <div className="card">
          <h3>Policy</h3>
          <Segmented label="Policy preset" options={PRESETS} value={preset} onChange={setPreset} />
          <label>Target error among accepted answers, α <b className="num" style={{ float: "right" }}>{alpha.toFixed(2)}</b></label>
          <Range label="Target error alpha" min={0.03} max={0.3} step={0.01} value={alpha} onChange={setAlpha} />
          <label>Cost cap per request <b className="num" style={{ float: "right" }}>${cap.toFixed(4)}</b></label>
          <Range label="Cost cap per request" min={0.0001} max={0.05} step={0.0001} value={cap} onChange={setCap} />
          <label>Knowledge base</label>
          <select value={domain} onChange={(e) => setDomain(e.target.value)}>
            <option value="">none</option><option value="customer_support">customer support</option>
            <option value="clinical">clinical</option><option value="fintech">fintech</option><option value="general_kb">wiki</option>
          </select>
          <label className="row" style={{ marginTop: 14 }}><input type="checkbox" checked={abstain} onChange={(e) => setAbstain(e.target.checked)} /> Allow abstaining when α cannot be met</label>
        </div>
        {x && (
          <div className="card">
            <h3>Why this route</h3>
            <Need c={res!} />
            {x.decision?.why.map((w) => <p className="small muted" key={w}>{w}</p>)}
            {x.notes?.map((n) => <p className="small" key={n} style={{ color: "var(--warn)" }}>{n}</p>)}
            {!!x.estimate?.neighbours?.length && (
              <>
                <h3 style={{ marginTop: 16 }}>Similar past requests</h3>
                {x.estimate.neighbours.map((nb) => (
                  <div className="small" key={nb.id} style={{ marginBottom: 8 }}>
                    <span className="num" style={{ color: "var(--mint)" }}>{nb.sim.toFixed(2)}</span> {nb.text}
                    <div className="muted mono">{Object.entries(nb.outcomes).map(([t, v]) => `${t}:${v ? "✓" : "✗"}`).join("  ")}</div>
                  </div>
                ))}
              </>
            )}
          </div>
        )}
      </div>

      <div className="grid">
        {!x && (
          <div className="card hello">
            <Orbit />
            <div style={{ position: "relative" }}>
              <span className="pill">{busy ? <ShinyText>estimating 13 routes</ShinyText> : "waiting for a request"}</span>
              <h2>Pick a demo, then Run</h2>
              <p>The planner scores every route before a model runs. Its choice, the graph it executed and the gate's verdict appear here.</p>
            </div>
          </div>
        )}
        {x && (
          <Reveal k={x.trace_id} className="grid">
            <div className="card">
              <div className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
                <span className="pill">route <DecryptedText text={x.route} /></span>
                {status && <span className={`badge ${status[0]}`}>{status[1]}</span>}
              </div>
              <div className="answer">{res!.answer}</div>
              <div className="kpis">
                <div className="kpi"><span>Equivalent cost</span><b><CountUp value={x.cost_usd} format={fmtUsd} /></b></div>
                <div className="kpi"><span>Latency</span><b><CountUp value={x.latency_ms} format={fmtMs} /></b></div>
                <div className="kpi"><span>P(correct)</span><b><CountUp value={x.p_correct ?? 0} format={fmtPct} /></b></div>
                <div className="kpi"><span>Repairs</span><b>{x.replans?.length ?? 0}</b></div>
              </div>
              {x.tau !== undefined && x.p_correct !== undefined && (
                <div className="small muted" style={{ marginTop: 18 }}>
                  Gate threshold τ {x.tau === null ? "not certified" : x.tau.toFixed(3)} for α {x.alpha}
                  <Gauge p={x.p_correct ?? 0} tau={x.tau} />
                </div>
              )}
              <div className="row" style={{ marginTop: 12 }}>
                <span className="small muted">Was this right?</span>
                <button className="chip" onClick={() => feedback(x.trace_id, true)}>Yes</button>
                <button className="chip" onClick={() => feedback(x.trace_id, false)}>No</button>
                <span className="small muted mono" style={{ marginLeft: "auto" }}>{x.trace_id}</span>
              </div>
            </div>
            {fixed && (
              <div className="card">
                <h3>Beside the fixed maximum pipeline ({fixed.x.route})</h3>
                <div className="grid g2">
                  <div><div className="small" style={{ color: "var(--mint)" }}>JustEnough</div><div className="answer small">{res!.answer}</div>
                    <div className="small mono muted">{usd(x.cost_usd)} · {ms(x.latency_ms)}</div></div>
                  <div><div className="small muted">Fixed {fixed.x.route}</div><div className="answer small">{fixed.answer}</div>
                    <div className="small mono muted">{usd(fixed.x.cost_usd)} · {ms(fixed.x.latency_ms)}</div></div>
                </div>
              </div>
            )}
            <div className="card">
              <h3>Execution graph<span className="sp" />{!!x.replans?.length && <span className="badge warn">{x.replans.length} repair{x.replans.length > 1 ? "s" : ""}</span>}</h3>
              <Dag plans={x.plans ?? []} runs={x.nodes ?? []} />
              {!!x.replans?.length && (
                <table style={{ marginTop: 12 }}>
                  <thead><tr><th>Step</th><th>Diagnosis</th><th>Repair</th><th className="num">P before</th><th className="num">Expected</th><th className="num">Actual</th></tr></thead>
                  <tbody>{x.replans.map((r) => (
                    <tr key={r.step}><td>{r.step}</td><td>{r.diagnosis}<div className="small muted">{r.evidence}</div></td><td className="mono">{r.repair}</td>
                      <td className="num">{pct(r.p_before)}</td><td className="num">{pct(r.expected_p_after)}</td><td className="num">{pct(r.actual_p_after ?? undefined)}</td></tr>
                  ))}</tbody>
                </table>
              )}
            </div>
            {x.decision && (
              <div className="card">
                <h3>Routes considered<span className="sp" /><span className="mono">planner {x.decision.planner_ms.toFixed(2)} ms</span></h3>
                <Routes chosen={x.decision.chosen} others={x.decision.routes_not_taken} />
              </div>
            )}
            {!x.passthrough && (
              <div className="card">
                <h3>What if the policy were different? No model calls</h3>
                <div className="chips">
                  {[[0.05, 0.01], [0.2, 0.01], [0.1, 0.0002], [0.1, 0.05]].map(([a, c]) => (
                    <button className="chip" key={`${a}-${c}`} onClick={() => tryWhatIf(a, c)}>α {a}, cap ${c}</button>
                  ))}
                </div>
                {whatIf && (
                  <p className="small" style={{ marginTop: 12 }}>Under α {whatIf.alpha} and cap ${whatIf.cap}, the planner would choose{" "}
                    <b className="mono" style={{ color: "var(--mint)" }}><DecryptedText text={whatIf.out.decision.chosen.route} /></b> (expected {pct(whatIf.out.decision.chosen.p_success)} success,{" "}
                    {usd(whatIf.out.decision.chosen.est_cost_usd)}) instead of <b className="mono">{whatIf.out.original_route}</b>.</p>
                )}
              </div>
            )}
          </Reveal>
        )}
      </div>
    </div>
  );
}
