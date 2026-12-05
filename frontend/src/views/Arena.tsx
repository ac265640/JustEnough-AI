import { useEffect, useState } from "react";
import { CartesianGrid, Label, Line, LineChart, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";
import { getJSON, pct } from "../api";
import { CountUp } from "../bits/CountUp";
import { Reveal } from "../bits/Reveal";

const f1 = (v: number) => `${v.toFixed(1)}%`;
const fUsd = (v: number) => `$${v.toFixed(2)}`;
const fX = (v: number) => `${v.toFixed(0)}%`;
const AX = { fontSize: 11, fill: "#7f8d91" };
const TIP = { background: "#0b1015", border: "1px solid rgba(255,255,255,.12)", borderRadius: 8, color: "#eef3f1" };

// Benchmark Arena reads the JSON reports that `make bench` writes and
// `make ui-data` copies into public/bench. Every number shown comes from a run.

type SimRow = { policy: string; success: number; cost_per_1k: number; lat_mean_s: number; lat_p95_s: number; n: number };
type Validity = { alpha: number; tau: number; certified: boolean; heldout_risk_accepted: number; heldout_coverage: number };
type Curve = { mean_p: number; frac_correct: number; n: number };
type Final = {
  rows: { system: string; success: number; success_ci: [number, number]; cost_per_1k: number; lat_mean_s: number; lat_p95_s: number }[];
  slices?: Record<string, Record<string, number>>;
  ablations?: { name: string; success: number; cost_per_1k: number; lat_mean_s: number; note: string }[];
};

function Missing({ what, cmd }: { what: string; cmd: string }) {
  return <div className="empty">{what} has not been generated yet. Run <code>{cmd}</code>.</div>;
}

export function Arena() {
  const [sim, setSim] = useState<{ rows: SimRow[] } | null>(null);
  const [ctl, setCtl] = useState<{ validity: Validity[] } | null>(null);
  const [rel, setRel] = useState<{ curve: Curve[]; scorers: { scorer: string; auc: number; ece: number; brier: number }[] } | null>(null);
  const [fin, setFin] = useState<Final | null>(null);

  useEffect(() => {
    getJSON<{ rows: SimRow[] }>("/bench/optimizer_sim_balanced.json").then(setSim);
    getJSON<{ validity: Validity[] }>("/bench/controller_replay.json").then(setCtl);
    getJSON<any>("/bench/reliability_report.json").then(setRel);
    getJSON<Final>("/bench/final.json").then(setFin);
  }, []);

  const pareto = (fin?.rows ?? sim?.rows?.map((r) => ({ ...r, system: r.policy })) ?? []).map((r: any) => ({
    name: r.system ?? r.policy, x: r.cost_per_1k, y: r.success * 100, z: 1,
  }));

  const rowsAll = (fin?.rows.map((r) => ({ name: r.system, success: r.success, cost: r.cost_per_1k })) ?? sim?.rows.map((r) => ({ name: r.policy, success: r.success, cost: r.cost_per_1k })) ?? []);
  const je = rowsAll.find((r) => r.name.startsWith("JustEnough"));
  const max = rowsAll.find((r) => r.name.startsWith("Max") || r.name.toLowerCase().includes("max"));
  const v10 = ctl?.validity.find((v) => v.alpha === 0.1);
  const fused = rel?.scorers?.[0];
  const big = { fontSize: 30 };

  return (
    <Reveal k="arena" className="grid">
      {je && (
        <div className="grid g4">
          <div className="card"><h3>JustEnough, correct</h3><div className="kpi" style={{ padding: 0, background: "none" }}><b style={big}><CountUp value={je.success * 100} format={f1} /></b></div><div className="small muted">{fin ? "live test run" : "offline replay, cal split"}</div></div>
          <div className="card"><h3>Cost per 1,000 requests</h3><div className="kpi" style={{ padding: 0, background: "none" }}><b style={big}><CountUp value={je.cost} format={fUsd} /></b></div><div className="small muted">equivalent cost, paid rates</div></div>
          {max && <div className="card"><h3>Cheaper than the strongest route</h3><div className="kpi" style={{ padding: 0, background: "none" }}><b style={{ ...big, color: "var(--mint)" }}><CountUp value={(1 - je.cost / max.cost) * 100} format={fX} /></b></div><div className="small muted">{max.name}: {pct(max.success, 1)} correct</div></div>}
          {v10 && <div className="card"><h3>Error among accepted, α 0.10</h3><div className="kpi" style={{ padding: 0, background: "none" }}><b style={big}><CountUp value={v10.heldout_risk_accepted * 100} format={f1} /></b></div><div className="small muted">held out{fused ? ` · AUC ${fused.auc.toFixed(3)}, ECE ${fused.ece.toFixed(3)}` : ""}</div></div>}
        </div>
      )}
      <div className="grid g2">
        <div className="card">
          <h3>Pareto: success vs cost per 1,000 requests</h3>
          {pareto.length ? (
            <ResponsiveContainer width="100%" height={300}>
              <ScatterChart margin={{ top: 10, right: 20, bottom: 30, left: 10 }}>
                <CartesianGrid stroke="rgba(255,255,255,0.06)" />
                <XAxis type="number" dataKey="x" name="cost" unit="$" tick={AX}><Label value="cost per 1k requests ($)" position="bottom" fontSize={11} /></XAxis>
                <YAxis type="number" dataKey="y" name="success" unit="%" domain={[40, 100]} ticks={[40, 50, 60, 70, 80, 90, 100]} tick={AX} />
                <ZAxis dataKey="z" range={[90, 90]} />
                <Tooltip formatter={(v: number) => v.toFixed(3)} labelFormatter={() => ""} content={({ payload }) =>
                  payload?.length ? <div className="card small" style={{ padding: "8px 10px" }}><b>{payload[0].payload.name}</b><br />{payload[0].payload.y.toFixed(1)}% · ${payload[0].payload.x.toFixed(4)}</div> : null} />
                <Scatter data={pareto} shape={(props: any) => {
                  const ours = String(props.payload.name).startsWith("JustEnough");
                  return (
                    <g>
                      {ours && <circle cx={props.cx} cy={props.cy} r={14} fill="none" stroke="#6ff0c0" opacity={0.35} />}
                      <circle cx={props.cx} cy={props.cy} r={ours ? 7 : 5} fill={ours ? "#6ff0c0" : "#0b1015"} stroke={ours ? "#6ff0c0" : "#b4c0c3"} strokeWidth={1.5} />
                      {/^(JustEnough|Max|Oracle|Fixed-S|Heuristic)/.test(String(props.payload.name)) && <text x={props.cx + (String(props.payload.name).startsWith("Max") ? -11 : 11)} y={props.cy + (String(props.payload.name).startsWith("Max") ? 20 : -10)} textAnchor={String(props.payload.name).startsWith("Max") ? "end" : "start"} fontSize={11} fill={ours ? "#6ff0c0" : "#7f8d91"}>{String(props.payload.name).replace(/ \(.*$/, "").replace(": RAG-L + verify", ", verified")}</text>}
                    </g>
                  );
                }} />
              </ScatterChart>
            </ResponsiveContainer>
          ) : <Missing what="The benchmark" cmd="make bench" />}
          {!!pareto.length && <div className="small muted">Hover a point for its route. Equivalent cost at published paid rates.</div>}
        </div>
        <div className="card">
          <h3>Reliability diagram (cal split, held out from fusion training)</h3>
          {rel ? (
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={rel.curve} margin={{ top: 10, right: 20, bottom: 30, left: 10 }}>
                <CartesianGrid stroke="rgba(255,255,255,0.06)" />
                <XAxis type="number" dataKey="mean_p" domain={[0, 1]} tick={AX}><Label value="predicted P(correct)" position="bottom" fontSize={11} /></XAxis>
                <YAxis type="number" domain={[0, 1]} tick={AX} />
                <Tooltip contentStyle={TIP} />
                <Line data={[{ mean_p: 0, frac_correct: 0 }, { mean_p: 1, frac_correct: 1 }]} dataKey="frac_correct" stroke="#4a5558" strokeDasharray="4 4" dot={false} />
                <Line dataKey="frac_correct" stroke="#6ff0c0" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          ) : <Missing what="The reliability report" cmd="make train" />}
          {rel && <table><tbody>{rel.scorers.map((s) => <tr key={s.scorer}><td>{s.scorer}</td><td className="num">AUC {s.auc.toFixed(3)}</td><td className="num">ECE {s.ece.toFixed(3)}</td></tr>)}</tbody></table>}
        </div>
      </div>

      <div className="grid g2">
        <div className="card">
          <h3>Alpha validity: error among accepted answers on held-out data</h3>
          {ctl ? (
            <table>
              <thead><tr><th className="num">Target alpha</th><th className="num">τ</th><th className="num">Measured error</th><th className="num">Coverage</th><th>Within target</th></tr></thead>
              <tbody>{ctl.validity.map((v) => (
                <tr key={v.alpha}><td className="num">{v.alpha}</td><td className="num">{v.certified ? v.tau.toFixed(3) : "not certified"}</td>
                  <td className="num">{Number.isNaN(v.heldout_risk_accepted) || v.heldout_risk_accepted === null ? "–" : v.heldout_risk_accepted.toFixed(3)}</td>
                  <td className="num">{pct(v.heldout_coverage, 1)}</td>
                  <td>{v.heldout_risk_accepted === null || Number.isNaN(v.heldout_risk_accepted) ? "–" : v.heldout_risk_accepted <= v.alpha ? <span className="badge ok">yes</span> : <span className="badge bad">no</span>}</td></tr>
              ))}</tbody>
            </table>
          ) : <Missing what="The controller replay" cmd="make train" />}
        </div>
        <div className="card">
          <h3>Systems</h3>
          {fin ? (
            <table>
              <thead><tr><th>System</th><th className="num">Success (95% CI)</th><th className="num">$ / 1k</th><th className="num">Mean s</th><th className="num">p95 s</th></tr></thead>
              <tbody>{fin.rows.map((r) => (
                <tr key={r.system} className={r.system.startsWith("JustEnough") ? "chosen" : ""}><td>{r.system}</td>
                  <td className="num">{pct(r.success, 1)} ({pct(r.success_ci[0], 1)}–{pct(r.success_ci[1], 1)})</td>
                  <td className="num">{r.cost_per_1k.toFixed(4)}</td><td className="num">{r.lat_mean_s.toFixed(2)}</td><td className="num">{r.lat_p95_s.toFixed(2)}</td></tr>
              ))}</tbody>
            </table>
          ) : sim ? (
            <table>
              <thead><tr><th>Policy (offline, cal)</th><th className="num">Success</th><th className="num">$ / 1k</th><th className="num">Mean s</th></tr></thead>
              <tbody>{sim.rows.map((r) => <tr key={r.policy} className={r.policy.startsWith("JustEnough") ? "chosen" : ""}><td>{r.policy}</td>
                <td className="num">{pct(r.success, 1)}</td><td className="num">{r.cost_per_1k.toFixed(4)}</td><td className="num">{r.lat_mean_s.toFixed(2)}</td></tr>)}</tbody>
            </table>
          ) : <Missing what="The system comparison" cmd="make bench" />}
        </div>
      </div>

      {fin?.slices && (
        <div className="card">
          <h3>Success by slice</h3>
          <table>
            <thead><tr><th>Slice</th>{Object.keys(Object.values(fin.slices)[0] ?? {}).map((s) => <th key={s} className="num">{s}</th>)}</tr></thead>
            <tbody>{Object.entries(fin.slices).map(([slice, row]) => (
              <tr key={slice}><td>{slice}</td>{Object.values(row).map((v, i) => (
                <td key={i} className="num" style={{ background: `rgba(111,240,192,${(v * 0.28).toFixed(2)})` }}>{pct(v)}</td>))}</tr>
            ))}</tbody>
          </table>
        </div>
      )}
      {fin?.ablations && (
        <div className="card">
          <h3>Ablations</h3>
          <table>
            <thead><tr><th>Variant</th><th className="num">Success</th><th className="num">$ / 1k</th><th className="num">Mean s</th><th>What it shows</th></tr></thead>
            <tbody>{fin.ablations.map((a) => <tr key={a.name}><td>{a.name}</td><td className="num">{pct(a.success, 1)}</td>
              <td className="num">{a.cost_per_1k.toFixed(4)}</td><td className="num">{a.lat_mean_s.toFixed(2)}</td><td className="small">{a.note}</td></tr>)}</tbody>
          </table>
        </div>
      )}
    </Reveal>
  );
}
