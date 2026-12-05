import { useEffect, useRef, useState } from "react";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { getJSON, ms, usd } from "../api";
import { CountUp } from "../bits/CountUp";
import { Reveal } from "../bits/Reveal";

const fInt = (v: number) => `${Math.round(v)}`;
const AX = { fontSize: 11, fill: "#7f8d91" };
const TIP = { background: "#151a1c", border: "1px solid rgba(255,255,255,.12)", borderRadius: 8, color: "#e8eef0" };

type Status = {
  cold_start: boolean;
  gates: Record<string, { tau: number; certified: boolean }>;
  circuits: Record<string, { provider: string; state: string; recent_failures: number; recent_calls: number }>;
  learner: { observed: number; memory_size: number; shadow_catches: number; drift: { novel_share: number; input_alarm: boolean; calibration_alarm: boolean } };
  bandit: { cluster: number; arm: string; mean: number; n_live: number }[];
};
type Ev = { type: string; trace_id: string; ts: number; [k: string]: unknown };
type Drift = { curves: Record<string, { start: number; success: number; cost_per_1k: number }[]> };

const ARMS = ["cache/tool", "small", "rag+medium", "medium+think/sc", "strong", "strong+verify"];

export function Ops() {
  const [st, setSt] = useState<Status | null>(null);
  const [events, setEvents] = useState<Ev[]>([]);
  const [ledger, setLedger] = useState<any[]>([]);
  const [drift, setDrift] = useState<Drift | null>(null);
  const es = useRef<EventSource | null>(null);

  useEffect(() => {
    const load = () => {
      getJSON<Status>("/v1/status").then(setSt);
      getJSON<{ data: any[] }>("/v1/traces?limit=100").then((r) => setLedger(r?.data ?? []));
    };
    load();
    const t = setInterval(load, 4000);
    getJSON<Drift>("/bench/drift_mock_db.json").then(setDrift);
    es.current = new EventSource("/v1/events");
    es.current.onmessage = (m) => {
      const ev = JSON.parse(m.data) as Ev;
      if (["node_started", "node_finished"].includes(ev.type)) return;
      setEvents((xs) => [ev, ...xs].slice(0, 200));
    };
    return () => { clearInterval(t); es.current?.close(); };
  }, []);

  const curve = drift
    ? drift.curves.with_learning.map((w, i) => ({
        window: `${w.start}`, learning: w.cost_per_1k, none: drift.curves.without_learning[i]?.cost_per_1k,
        learningOk: w.success * 100, noneOk: (drift.curves.without_learning[i]?.success ?? 0) * 100,
      }))
    : [];
  const spent = ledger.reduce((a, r) => a + (r.cost_usd ?? 0), 0);
  const catches = events.filter((e) => e.type === "shadow_audit_caught");
  const clusters = st ? Array.from(new Set(st.bandit.map((b) => b.cluster))).sort((a, b) => a - b) : [];

  return (
    <Reveal k="ops" className="grid">
      <div className="grid g3">
        <div className="card">
          <h3>Learning</h3>
          {st ? (
            <div className="kpis" style={{ gridTemplateColumns: "1fr 1fr", marginTop: 0 }}>
              <div className="kpi"><span>Outcomes learned</span><b><CountUp value={st.learner.observed} format={fInt} /></b></div>
              <div className="kpi"><span>Memory size</span><b><CountUp value={st.learner.memory_size} format={fInt} /></b></div>
              <div className="kpi"><span>Shadow catches</span><b><CountUp value={st.learner.shadow_catches} format={fInt} /></b></div>
              <div className="kpi"><span>Novel traffic</span><b>{(st.learner.drift.novel_share * 100).toFixed(0)}%</b></div>
            </div>
          ) : <div className="empty">Gateway not reachable.</div>}
          {st?.learner.drift.input_alarm && <p className="badge warn">input drift alarm</p>}
          {st?.learner.drift.calibration_alarm && <p className="badge bad">calibration drift alarm</p>}
          {st?.cold_start && <p className="small" style={{ color: "var(--warn)" }}>Cold start: trained artefacts missing, gate uncertified.</p>}
        </div>
        <div className="card">
          <h3>Provider health</h3>
          {st ? Object.values(st.circuits).map((c) => (
            <div className="row" key={c.provider} style={{ justifyContent: "space-between", margin: "6px 0" }}>
              <span className="mono">{c.provider}</span>
              <span className="small muted">{c.recent_failures}/{c.recent_calls} recent failures</span>
              <span className={`badge ${c.state === "closed" ? "ok" : c.state === "open" ? "bad" : "warn"}`}>{c.state}</span>
            </div>
          )) : <div className="empty">–</div>}
          <h3 style={{ marginTop: 14 }}>Gates</h3>
          {st && Object.entries(st.gates).map(([a, g]) => (
            <div className="small row" key={a} style={{ justifyContent: "space-between" }}><span>alpha {a}</span><span className="mono">{g.certified ? `τ ${g.tau.toFixed(3)}` : "not certified"}</span></div>
          ))}
        </div>
        <div className="card">
          <h3>Cost ledger (last {ledger.length} requests)</h3>
          <div className="kpis" style={{ gridTemplateColumns: "1fr 1fr", marginTop: 0 }}>
            <div className="kpi"><span>Real spend</span><b>{usd(spent)}</b></div>
            <div className="kpi"><span>Per request</span><b>{usd(ledger.length ? spent / ledger.length : 0)}</b></div>
          </div>
          <div className="feed" style={{ maxHeight: 180, marginTop: 10 }}>
            {ledger.map((r) => <div key={r.trace_id} className="small"><span className="mono">{r.route}</span> {usd(r.cost_usd)} · {ms(r.latency_ms)} · {String(r.question).slice(0, 60)}</div>)}
          </div>
        </div>
      </div>

      <div className="grid g2">
        <div className="card">
          <h3>Drift injection: cost per 1k requests on a new domain</h3>
          {curve.length ? (
            <ResponsiveContainer width="100%" height={280}>
              <LineChart data={curve} margin={{ top: 10, right: 20, bottom: 10, left: 0 }}>
                <CartesianGrid stroke="rgba(255,255,255,0.06)" />
                <XAxis dataKey="window" tick={AX} />
                <YAxis tick={AX} />
                <Tooltip contentStyle={TIP} />
                <Legend />
                <Line dataKey="none" name="without learning ($/1k)" stroke="#4a5558" strokeWidth={2} />
                <Line dataKey="learning" name="with learning ($/1k)" stroke="#8fd0c4" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          ) : <div className="empty">Run <code>make drift</code> to generate the drift experiment.</div>}
        </div>
        <div className="card">
          <h3>Bandit: posterior success by cluster × macro-arm</h3>
          {st && clusters.length ? (
            <div className="scroll-x"><table>
              <thead><tr><th>Cluster</th>{ARMS.map((a) => <th key={a} className="num">{a}</th>)}</tr></thead>
              <tbody>{clusters.map((c) => (
                <tr key={c}><td>{c}</td>{ARMS.map((a) => {
                  const cell = st.bandit.find((b) => b.cluster === c && b.arm === a);
                  return <td key={a} className="num" title={cell ? `${cell.n_live} live outcomes` : "no data"}
                             style={{ background: cell ? `rgba(143,208,196,${(cell.mean * 0.32).toFixed(2)})` : undefined }}>{cell ? cell.mean.toFixed(2) : "–"}</td>;
                })}</tr>
              ))}</tbody>
            </table></div>
          ) : <div className="empty">No bandit state yet.</div>}
        </div>
      </div>

      <div className="grid g2">
        <div className="card">
          <h3>Caught by shadow audit</h3>
          <div className="feed">
            {catches.length ? catches.map((e, i) => (
              <div key={i}><b className="mono">{String(e.route)}</b> {String(e.question)}
                <div className="muted">cheap: {String(e.cheap_answer)}<br />audit: {String(e.audit_answer)}</div></div>
            )) : <div className="empty">No disagreements caught yet.</div>}
          </div>
        </div>
        <div className="card">
          <h3>Live events</h3>
          <div className="feed">
            {events.length ? events.map((e, i) => (
              <div key={i}><span className="mono muted">{new Date(e.ts * 1000).toLocaleTimeString()}</span> <b>{e.type}</b>{" "}
                <span className="small muted">{Object.entries(e).filter(([k]) => !["type", "ts", "trace_id"].includes(k)).map(([k, v]) => `${k}=${typeof v === "number" ? +v.toFixed?.(4) : String(v)}`).join("  ")}</span></div>
            )) : <div className="empty">Waiting for traffic…</div>}
          </div>
        </div>
      </div>
    </Reveal>
  );
}
