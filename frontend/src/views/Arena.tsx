import { useEffect, useState } from "react";
import { CartesianGrid, Label, Line, LineChart, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";
import { getJSON, pct } from "../api";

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

  return (
    <div className="grid">
      <div className="grid g2">
        <div className="card">
          <h3>Pareto: success vs cost per 1,000 requests</h3>
          {pareto.length ? (
            <ResponsiveContainer width="100%" height={300}>
              <ScatterChart margin={{ top: 10, right: 20, bottom: 30, left: 10 }}>
                <CartesianGrid stroke="#ebe9e2" />
                <XAxis type="number" dataKey="x" name="cost" unit="$" tick={{ fontSize: 11 }}><Label value="cost per 1k requests ($)" position="bottom" fontSize={11} /></XAxis>
                <YAxis type="number" dataKey="y" name="success" unit="%" domain={["auto", 100]} tick={{ fontSize: 11 }} />
                <ZAxis dataKey="z" range={[90, 90]} />
                <Tooltip formatter={(v: number) => v.toFixed(3)} labelFormatter={() => ""} content={({ payload }) =>
                  payload?.length ? <div className="card small"><b>{payload[0].payload.name}</b><br />{payload[0].payload.y.toFixed(1)}% · ${payload[0].payload.x.toFixed(4)}</div> : null} />
                <Scatter data={pareto} fill="#0f766e" />
              </ScatterChart>
            </ResponsiveContainer>
          ) : <Missing what="The benchmark" cmd="make bench" />}
          {!!pareto.length && <div className="small muted">{pareto.map((p) => p.name).join(" · ")}</div>}
        </div>
        <div className="card">
          <h3>Reliability diagram (cal split, held out from fusion training)</h3>
          {rel ? (
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={rel.curve} margin={{ top: 10, right: 20, bottom: 30, left: 10 }}>
                <CartesianGrid stroke="#ebe9e2" />
                <XAxis type="number" dataKey="mean_p" domain={[0, 1]} tick={{ fontSize: 11 }}><Label value="predicted P(correct)" position="bottom" fontSize={11} /></XAxis>
                <YAxis type="number" domain={[0, 1]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Line data={[{ mean_p: 0, frac_correct: 0 }, { mean_p: 1, frac_correct: 1 }]} dataKey="frac_correct" stroke="#c9c6bc" strokeDasharray="4 4" dot={false} />
                <Line dataKey="frac_correct" stroke="#0f766e" strokeWidth={2} />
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
                <td key={i} className="num" style={{ background: `rgba(15,118,110,${(v * 0.35).toFixed(2)})` }}>{pct(v)}</td>))}</tr>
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
    </div>
  );
}
