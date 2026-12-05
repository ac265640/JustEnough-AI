import { useEffect, useRef, useState } from "react";
import { api, getJSON, ms, usd } from "../api";
import { CountUp } from "../bits/CountUp";
import { Reveal } from "../bits/Reveal";
import { ROUTE_NAME } from "../bits/RouteMap";
import { HandNote } from "../bits/Scribble";

const fInt = (v: number) => `${Math.round(v)}`;

type Cell = { cluster: number; arm: string; mean: number; alpha?: number; beta?: number; n_live: number };
type Status = {
  cold_start: boolean;
  gates: Record<string, { tau: number; certified: boolean }>;
  circuits: Record<string, { provider: string; state: string; recent_failures: number; recent_calls: number }>;
  learner: { observed: number; memory_size: number; shadow_catches: number; drift: { novel_share: number; input_alarm: boolean; calibration_alarm: boolean } };
  bandit: Cell[];
};
type Ev = { type: string; trace_id: string; ts: number; [k: string]: unknown };
type Row = { i: number; route: string; success: boolean; cost: number; lat_ms: number };
type Drift = { rows: { with_learning: Row[]; without_learning: Row[] } };

const ARMS = ["cache/tool", "small", "rag+medium", "medium+think/sc", "strong", "strong+verify"];
const ARM_SAY: Record<string, string> = {
  "cache/tool": "a tool (calculator, dates, database) or the answer cache",
  small: "Qwen3 1.7B on the laptop",
  "rag+medium": "retrieval, then Gemma 4 26B",
  "medium+think/sc": "Gemma 4 26B thinking or voting",
  strong: "GPT-OSS 120B",
  "strong+verify": "retrieval, GPT-OSS 120B and a verifier",
};

/* ---------- drift replay: watch the router learn a domain it has never seen ---------- */
function DriftReplay({ d }: { d: Drift }) {
  const A = d.rows.without_learning, B = d.rows.with_learning, N = Math.min(A.length, B.length);
  const [k, setK] = useState(N);
  const [playing, setPlaying] = useState(false);
  const [played, setPlayed] = useState(false);
  const timer = useRef<number>();
  const play = () => {
    clearInterval(timer.current);
    setK(0); setPlaying(true); setPlayed(true);
    let i = 0;
    timer.current = window.setInterval(() => {
      i += 1; setK(i);
      if (i >= N) { clearInterval(timer.current); setPlaying(false); }
    }, matchMedia("(prefers-reduced-motion: reduce)").matches ? 10 : 260);
  };
  useEffect(() => () => clearInterval(timer.current), []);
  const ok = (rows: Row[]) => rows.slice(0, k).filter((r) => r.success).length;
  const tool = (rows: Row[]) => rows.slice(0, k).filter((r) => r.route.startsWith("T1")).length;
  const firstTool = B.findIndex((r, i) => r.route.startsWith("T1") && r.success && !A[i].route.startsWith("T1"));
  const W = 1000, H = 180, pad = { l: 40, r: 16, t: 12, b: 26 };
  const X = (i: number) => pad.l + (i / Math.max(1, N)) * (W - pad.l - pad.r);
  const Y = (v: number) => pad.t + (1 - v) * (H - pad.t - pad.b);
  const cum = (rows: Row[]) => rows.slice(0, k).reduce<{ s: number; pts: string[] }>((acc, r, i) => {
    acc.s += r.success ? 1 : 0; acc.pts.push(`${i ? "L" : "M"}${X(i + 1)},${Y(acc.s / (i + 1))}`); return acc;
  }, { s: 0, pts: [] }).pts.join(" ");
  const lane = (rows: Row[], label: string, cls: string) => (
    <div className={`dr-lane ${cls}`}>
      <div className="dr-lane__h"><b>{label}</b><span className="num">{ok(rows)} / {k} right</span></div>
      <div className="dr-tiles" style={{ gridTemplateColumns: `repeat(${N}, minmax(0, 1fr))` }}>
        {rows.slice(0, N).map((r, i) => (
          <i key={i} className={`${i < k ? (r.success ? "ok" : "no") : ""} ${i < k && r.route.startsWith("T1") ? "tool" : ""}`}
             title={`Request ${i + 1}: ${ROUTE_NAME[r.route] ?? r.route} → ${r.success ? "right" : "wrong"}`}>{i < k ? r.route.replace(/^T/, "") : ""}</i>
        ))}
      </div>
    </div>
  );
  return (
    <div className="dr">
      <div className="dr-ctl">
        <button className="btn" onClick={play} disabled={playing}>{playing ? "Replaying…" : k >= N ? "▶ Replay the stream" : "▶ Play"}</button>
        {!played && <HandNote arrow="left" tilt={-3} className="hand--inline">press it, watch the tiles turn mint</HandNote>}
        <input type="range" min={0} max={N} value={k} onChange={(e) => { clearInterval(timer.current); setPlaying(false); setK(+e.target.value); }} aria-label="Requests shown" style={{ ["--fill" as string]: `${(k / N) * 100}%` }} />
        <span className="num small muted">request {k} of {N}</span>
      </div>
      {lane(A, "Without learning", "is-off")}
      {lane(B, "With learning", "is-on")}
      <svg viewBox={`0 0 ${W} ${H}`} className="dr-svg" role="img" aria-label="Running share of right answers, with and without learning">
        {[0, 0.5, 1].map((t) => <g key={t}><line x1={pad.l} x2={W - pad.r} y1={Y(t)} y2={Y(t)} className="pz-grid" /><text x={pad.l - 8} y={Y(t) + 4} textAnchor="end" className="pz-ax">{t * 100}%</text></g>)}
        <path d={cum(A)} className="dr-l off" />
        <path d={cum(B)} className="dr-l on" />
        {k > 0 && <><circle cx={X(k)} cy={Y(ok(B) / k)} r="5" className="dr-dot on" /><circle cx={X(k)} cy={Y(ok(A) / k)} r="5" className="dr-dot off" /></>}
        <text x={W - pad.r} y={H - 6} textAnchor="end" className="pz-ax">running share of right answers, request by request →</text>
        {k >= Math.min(N, firstTool + 3) && firstTool >= 0 && <g className="dr-ann"><path d={`M${X(firstTool + 1) + 60},${Y(0.92)} C${X(firstTool + 1) + 30},${Y(0.9)} ${X(firstTool + 1) + 6},${Y(0.55)} ${X(firstTool + 1)},${Y(B.slice(0, firstTool + 1).filter((r) => r.success).length / (firstTool + 1)) - 8}`} pathLength={1} />
          <text x={X(firstTool + 1) + 66} y={Y(0.92) + 6} className="pz-hand">request {firstTool + 1}: it learns to use the database tool</text></g>}
      </svg>
      <p className="dr-say">{k === 0 ? "A stream of questions about a customer database arrives. The router was trained without ever seeing one." : <>
        After {k} requests, the learning router has {ok(B)} right against {ok(A)}. It sent <b className="mint">{tool(B)}</b> to the database tool, where the frozen router sent only <b>{tool(A)}</b> and kept guessing with the small model.
        {k >= N && <> Each outcome it saw went into its memory and its bandit, so the next similar question was routed better. No retraining, no redeploy.</>}</>}</p>
    </div>
  );
}

/* ---------- bandit heatmap ---------- */
function Bandit({ cells }: { cells: Cell[] }) {
  const [hov, setHov] = useState<Cell | null>(null);
  const clusters = Array.from(new Set(cells.map((b) => b.cluster))).sort((a, b) => a - b);
  const get = (c: number, a: string) => cells.find((b) => b.cluster === c && b.arm === a);
  return (
    <div className="bh">
      <div className="bh-grid" style={{ gridTemplateColumns: `64px repeat(${ARMS.length}, minmax(0, 1fr))` }} onPointerLeave={() => setHov(null)}>
        <span />
        {ARMS.map((a) => <span key={a} className="bh-col">{a}</span>)}
        {clusters.map((c) => {
          const best = Math.max(...ARMS.map((a) => get(c, a)?.mean ?? 0));
          return [
            <span key={`l${c}`} className="bh-row">group {c + 1}</span>,
            ...ARMS.map((a) => {
              const cell = get(c, a);
              return (
                <button key={`${c}${a}`} className={`bh-cell ${cell && cell.mean === best ? "is-best" : ""} ${hov === cell ? "is-on" : ""}`}
                  style={{ ["--v" as string]: cell ? cell.mean : 0 }} onPointerEnter={() => cell && setHov(cell)} onFocus={() => cell && setHov(cell)}
                  aria-label={cell ? `group ${c + 1}, ${a}: ${cell.mean.toFixed(2)}` : "no data"}>
                  {cell ? cell.mean.toFixed(2) : "–"}
                </button>
              );
            }),
          ];
        })}
      </div>
      <p className="bh-say">{hov
        ? <>For requests like <b>group {hov.cluster + 1}</b>, the bandit believes <b>{ARM_SAY[hov.arm]}</b> is right <b className="mint">{Math.round(hov.mean * 100)}%</b> of the time
          {hov.alpha !== undefined && hov.beta !== undefined ? <> (Beta {hov.alpha.toFixed(1)}, {hov.beta.toFixed(1)}: warm-started from labelled runs)</> : null}
          {hov.n_live ? <>, updated by {hov.n_live} live outcomes.</> : <>; no live outcomes have moved it yet.</>}</>
        : <>Requests are grouped by meaning into {clusters.length} groups. Each cell is how often a kind of route has been right for that group; the outlined cell is the current favourite. Hover a cell. Every live outcome nudges one cell.</>}</p>
    </div>
  );
}

export function Ops() {
  const [st, setSt] = useState<Status | null>(null);
  const [down, setDown] = useState(false);
  const [events, setEvents] = useState<Ev[]>([]);
  const [ledger, setLedger] = useState<any[]>([]);
  const [drift, setDrift] = useState<Drift | null>(null);
  const es = useRef<EventSource | null>(null);

  useEffect(() => {
    const load = () => {
      getJSON<Status>("/v1/status").then((s) => { setSt(s); setDown(!s); });
      getJSON<{ data: any[] }>("/v1/traces?limit=100").then((r) => setLedger(r?.data ?? []));
    };
    load();
    const t = setInterval(load, 4000);
    getJSON<Drift>("/bench/drift_mock_db.json").then(setDrift);
    es.current = new EventSource(api("/v1/events"));
    es.current.onmessage = (m) => {
      const ev = JSON.parse(m.data) as Ev;
      if (["node_started", "node_finished"].includes(ev.type)) return;
      setEvents((xs) => [ev, ...xs].slice(0, 200));
    };
    return () => { clearInterval(t); es.current?.close(); };
  }, []);

  const spent = ledger.reduce((a, r) => a + (r.cost_usd ?? 0), 0);
  const shadow = ledger.reduce((a, r) => a + (r.shadow_cost_usd ?? 0), 0);
  const catches = events.filter((e) => e.type === "shadow_audit_caught");
  const toCC = <a href="#command" className="link">Ask something in the Command Center</a>;

  return (
    <Reveal k="ops" className="grid">
      <div className="ar-kpis">
        <div><span>Outcomes learned this session</span><b className="num">{st ? <CountUp value={st.learner.observed} format={fInt} /> : "–"}</b><em>each answer's result, fed back to the router</em></div>
        <div><span>Examples in memory</span><b className="num">{st ? <CountUp value={st.learner.memory_size} format={fInt} /> : "–"}</b><em>past questions it can compare against</em></div>
        <div className="is-mint"><span>Cost of the last {ledger.length} requests</span><b className="num">{usd(spent)}</b><em>at paid rates{shadow > 0 ? `, plus ${usd(shadow)} of laptop compute` : ""}; billed $0 on free tiers</em></div>
        <div><span>Wrong answers caught by audit</span><b className="num">{st ? <CountUp value={st.learner.shadow_catches} format={fInt} /> : "–"}</b><em>a stronger route re-checks a sample</em></div>
      </div>
      {down && <div className="empty">The gateway is not answering on port 8000. Start it with <code>make gateway</code>; the charts from stored runs below still work.</div>}
      {st?.cold_start && <p className="small" style={{ color: "var(--warn)" }}>Cold start: trained artefacts are missing, so the gate certifies nothing.</p>}

      <section className="card ar-sec">
        <header className="ar-h"><span className="ar-n">1</span><div><h3>Watch it learn a domain it has never seen</h3><p>The same 33 database questions, replayed through two routers. One is frozen; the other learns from each outcome. Press play: every tile is one request, mint when it was right, and the number is the route it took.</p></div></header>
        {drift ? <DriftReplay d={drift} /> : <div className="empty">Run <code>make drift</code> to generate the drift experiment.</div>}
      </section>

      <div className="grid g2">
        <section className="card ar-sec">
          <header className="ar-h"><span className="ar-n">2</span><div><h3>What the router believes</h3><p>A Thompson-sampling bandit keeps a belief per kind of request and kind of route. Live outcomes pull the planner's predictions toward what actually worked.</p></div></header>
          {st?.bandit.length ? <Bandit cells={st.bandit} /> : <div className="empty">{down ? "Needs the gateway running." : "No bandit state yet."}</div>}
        </section>
        <section className="card ar-sec">
          <header className="ar-h"><span className="ar-n">3</span><div><h3>Health and guarantees</h3><p>Each provider sits behind a circuit breaker; if one fails, its routes fall back to the next model. The gate's τ per α comes from the calibration run.</p></div></header>
          {st ? (
            <>
              <div className="hp">
                {Object.values(st.circuits).map((c) => (
                  <div key={c.provider} className={`hp-c is-${c.state}`}>
                    <i /><b>{c.provider}</b><span>{c.state === "closed" ? "healthy" : c.state === "open" ? "tripped, falling back" : "testing again"}</span>
                    <em className="num">{c.recent_failures}/{c.recent_calls} failed</em>
                  </div>
                ))}
              </div>
              <div className="gates">
                {Object.entries(st.gates).map(([a, g]) => (
                  <div key={a} className={g.certified ? "" : "is-no"}><span className="num">α {a}</span><b className="num">{g.certified ? `τ ${g.tau.toFixed(3)}` : "refuses"}</b></div>
                ))}
              </div>
            </>
          ) : <div className="empty">Needs the gateway running.</div>}
        </section>
      </div>

      <div className="grid g2">
        <section className="card ar-sec">
          <header className="ar-h"><span className="ar-n">4</span><div><h3>Every request, with its bill</h3><p>The ledger of this gateway: route, cost at paid rates and time for each request.</p></div></header>
          <div className="feed ledger">
            {ledger.length ? ledger.map((r) => (
              <div key={r.trace_id}><span className="mono rt">{r.route}</span><span className="q">{String(r.question).slice(0, 70)}</span><span className="num muted">{usd(r.cost_usd)}</span><span className="num muted">{ms(r.latency_ms)}</span></div>
            )) : <div className="empty">No requests yet. {toCC} and it will appear here with its cost.</div>}
          </div>
        </section>
        <section className="card ar-sec">
          <header className="ar-h"><span className="ar-n">5</span><div><h3>Live events</h3><p>Plans, gate decisions, repairs and audits as they happen.</p></div></header>
          <div className="feed">
            {catches.map((e, i) => (
              <div key={`c${i}`} className="catch"><b>Audit caught a wrong answer</b> on <span className="mono">{String(e.route)}</span>: {String(e.question)}
                <div className="muted">cheap: {String(e.cheap_answer)}<br />audit: {String(e.audit_answer)}</div></div>
            ))}
            {events.filter((e) => e.type !== "shadow_audit_caught").map((e, i) => (
              <div key={i}><span className="mono muted">{new Date(e.ts * 1000).toLocaleTimeString()}</span> <b>{e.type.replace(/_/g, " ")}</b>{" "}
                <span className="small muted">{Object.entries(e).filter(([k]) => !["type", "ts", "trace_id"].includes(k)).map(([k, v]) => `${k}=${typeof v === "number" ? +v.toFixed?.(4) : String(v)}`).join("  ")}</span></div>
            ))}
            {!events.length && <div className="empty">Listening. {toCC} and watch its plan, gate and answer stream in here.</div>}
          </div>
        </section>
      </div>
    </Reveal>
  );
}
