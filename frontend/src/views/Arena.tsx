import { useEffect, useState } from "react";
import { getJSON, pct } from "../api";
import { CountUp } from "../bits/CountUp";
import { Reveal } from "../bits/Reveal";
import { ROUTE_NAME } from "../bits/RouteMap";
import { Tape, Under } from "../bits/Scribble";
import { Gate, GateExplorer, Pareto, Pt, ScorerBars, V } from "./ArenaViz";

const f1 = (v: number) => `${v.toFixed(1)}%`;
const fUsd = (v: number) => `$${v.toFixed(2)}`;
const fX = (v: number) => `${v.toFixed(0)}%`;

// Benchmark Arena reads the JSON reports that `make bench` writes and
// `make ui-data` copies into public/bench. Every number shown comes from a run.

type SimRow = { policy: string; success: number; cost_per_1k: number; lat_mean_s: number; lat_p95_s: number; n: number };
type Curve = { mean_p: number; frac_correct: number; n: number };
type Final = {
  rows: { system: string; n?: number; success: number; success_ci: [number, number]; cost_per_1k: number; lat_mean_s: number; lat_p95_s: number }[];
  slices?: Record<string, Record<string, number>>;
  ablations?: { name: string; success: number; cost_per_1k: number; lat_mean_s: number; note: string }[];
  justenough?: { accepted_share: number; error_among_accepted: number | null; route_mix?: Record<string, number> };
};

const MIXC: Record<string, string> = { T1: "#9be7ff", T1d: "#9be7ff", T1db: "#9be7ff", T2: "#6ff0c0", T3: "#c9b6ff", T4: "#c9b6ff", T5: "#c9b6ff", T7: "#ffb84d", T8: "#ff7a6b", T11: "#ff7a6b" };

function Missing({ what, cmd }: { what: string; cmd: string }) {
  return <div className="empty">{what} has not been generated yet. Run <code>{cmd}</code>.</div>;
}

function Mix({ mix }: { mix: Record<string, number> }) {
  const [hov, setHov] = useState<string | null>(null);
  const total = Object.values(mix).reduce((a, b) => a + b, 0);
  const entries = Object.entries(mix).sort((a, b) => b[1] - a[1]);
  const local = entries.filter(([r]) => /^T(1|2)/.test(r)).reduce((a, [, n]) => a + n, 0);
  return (
    <div className="mix">
      <div className="mix__bar" onPointerLeave={() => setHov(null)}>
        {entries.map(([r, n]) => (
          <button key={r} style={{ flexGrow: n, background: MIXC[r] ?? "#75838a" }} className={hov && hov !== r ? "is-dim" : ""} onPointerEnter={() => setHov(r)} onFocus={() => setHov(r)} aria-label={`${r}: ${n} requests`}>
            {n / total > 0.07 && <span>{r}</span>}
          </button>
        ))}
      </div>
      <p className="mix__say">{hov
        ? <><b>{mix[hov]} of {total}</b> requests ({pct(mix[hov] / total, 0)}) went to <b>{hov}</b>: {ROUTE_NAME[hov] ?? hov}.</>
        : <><b className="mint">{local} of {total}</b> requests never needed a cloud model: a tool or the laptop's Qwen3 handled them. Hover a segment.</>}</p>
    </div>
  );
}

export function Arena() {
  const [sim, setSim] = useState<{ rows: SimRow[]; mix?: Record<string, number> } | null>(null);
  const [ctl, setCtl] = useState<{ validity: V[]; gates?: Record<string, Gate> } | null>(null);
  const [rel, setRel] = useState<{ curve: Curve[]; scorers: { scorer: string; auc: number; ece: number; brier: number }[] } | null>(null);
  const [fin, setFin] = useState<Final | null>(null);
  const [table, setTable] = useState(true);

  useEffect(() => {
    getJSON<{ rows: SimRow[] }>("/bench/optimizer_sim_balanced.json").then(setSim);
    getJSON<{ validity: V[] }>("/bench/controller_replay.json").then(setCtl);
    getJSON<any>("/bench/reliability_report.json").then(setRel);
    getJSON<Final>("/bench/final.json").then(setFin);
  }, []);

  const lat = new Map(sim?.rows.map((r) => [r.policy, r.lat_mean_s]) ?? []);
  const pts: Pt[] = fin?.rows.map((r) => ({ name: r.system, success: r.success * 100, cost: r.cost_per_1k, lat: r.lat_mean_s }))
    ?? sim?.rows.map((r) => ({ name: r.policy, success: r.success * 100, cost: r.cost_per_1k, lat: lat.get(r.policy) })) ?? [];
  const je = pts.find((r) => r.name.startsWith("JustEnough"));
  const max = pts.find((r) => /^(fixed-)?max(?!-local)/i.test(r.name));
  const v10 = ctl?.validity.find((v) => v.alpha === 0.1);
  const fused = rel?.scorers?.[0];
  const source = fin ? "live test run" : `offline replay of ${sim?.rows[0]?.n ?? 279} recorded calibration questions`;

  return (
    <Reveal k="arena" className="grid">
      {je && (
        <div className="ar-kpis">
          <div><span>Answered correctly</span><b className="num"><CountUp value={je.success} format={f1} /></b><em>{max ? `the maximum pipeline: ${max.success.toFixed(1)}%` : source}</em></div>
          <div><span>Cost per 1,000 requests</span><b className="num"><CountUp value={je.cost} format={fUsd} /></b><em>{max ? `the maximum pipeline: $${max.cost.toFixed(2)}` : "at published paid rates"}</em></div>
          {max && <div className="is-mint"><span>Cheaper than the maximum pipeline</span><b className="num"><Under color="amber"><CountUp value={(1 - je.cost / max.cost) * 100} format={fX} /></Under></b><em>with more answers right, not fewer</em></div>}
          {fin?.justenough?.error_among_accepted != null ? <div><span>Wrong among certified, α 10%</span><b className="num"><CountUp value={fin.justenough.error_among_accepted * 100} format={f1} /></b><em>{Math.round(fin.justenough.accepted_share * 100)}% of test answers certified · target ≤ 10%</em></div>
          : v10?.heldout_risk_accepted != null && <div><span>Wrong among certified, α 10%</span><b className="num"><CountUp value={v10.heldout_risk_accepted * 100} format={f1} /></b><em>held-out questions{fused ? ` · scorer AUC ${fused.auc.toFixed(3)}` : ""}</em></div>}
        </div>
      )}
      <p className="ar-src small muted">Source: {source}. Equivalent cost uses each provider's published paid rate, so free tiers do not flatter the numbers.</p>

      <section className="card ar-sec">
        <header className="ar-h"><span className="ar-n">1</span><div><h3>Quality against cost, every strategy</h3><p>Each dot is one way to answer the same questions. Up is more correct, left is cheaper; the shaded corner is where anything beating JustEnough would have to sit. Hover a dot.</p></div></header>
        {pts.length ? (
          <div className="ar-pz">
            <Pareto pts={pts} />
            <aside>
              <h4>What JustEnough chose{fin?.justenough?.route_mix ? ` (live test run, ${fin.rows[0]?.n ?? 150} questions)` : sim?.mix ? " (calibration replay)" : ""}</h4>
              {fin?.justenough?.route_mix ? <Mix mix={fin.justenough.route_mix} /> : sim?.mix ? <Mix mix={sim.mix} /> : <p className="small muted">Route mix appears after <code>make bench</code>.</p>}
              <div className="ar-sticky paper paper--note">
                <Tape className="ar-sticky__tape" />
                <h4 className="hand-font">why it beats “always the best model”</h4>
                <ul className="ar-why">
                  <li>Most questions are easy. Sending them to a 120B model costs money and buys nothing.</li>
                  <li>The hard ones still get retrieval, the strong model and a verifier.</li>
                  <li>When an answer looks shaky, it is repaired instead of returned.</li>
                </ul>
              </div>
            </aside>
          </div>
        ) : <Missing what="The benchmark" cmd="make bench" />}
      </section>

      <section className="card ar-sec">
        <header className="ar-h"><span className="ar-n">2</span><div><h3>The guarantee, try it</h3><p>You set how often a certified answer may be wrong. A scorer rates every answer, and Learn-then-Test picks the cut-off τ so the promise holds with 90% confidence. Slide α and watch τ, the accepted region and the measured error move.</p></div></header>
        {ctl && rel ? <GateExplorer validity={ctl.validity} curve={rel.curve} gates={ctl.gates} /> : <Missing what="The controller replay" cmd="make train" />}
        <p className="small muted ar-foot">Fitted on half of the calibration answers, measured on the other half it never saw. Dots on the chart are groups of answers: bigger means more answers, and a dot on the dashed diagonal means the scorer's confidence matched reality.</p>
      </section>

      <div className="grid g2">
        <section className="card ar-sec">
          <header className="ar-h"><span className="ar-n">3</span><div><h3>Can it tell right from wrong?</h3><p>The gate is only as good as its scorer. Each bar is one signal on its own; the top bar is all of them fused and calibrated.</p></div></header>
          {rel ? <ScorerBars scorers={rel.scorers} /> : <Missing what="The reliability report" cmd="make train" />}
        </section>
        <section className="card ar-sec">
          <header className="ar-h"><span className="ar-n">4</span><div><h3>Every number, in a table</h3><p>The rows behind the chart, for anyone who wants to check.</p></div></header>
          {!table ? <button className="btn" onClick={() => setTable(true)}>Show the full table</button> : fin ? (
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
              <thead><tr><th>Strategy</th><th className="num">Success</th><th className="num">$ / 1k</th><th className="num">Mean s</th></tr></thead>
              <tbody>{sim.rows.map((r) => <tr key={r.policy} className={r.policy.startsWith("JustEnough") ? "chosen" : ""}><td>{r.policy}</td>
                <td className="num">{pct(r.success, 1)}</td><td className="num">{r.cost_per_1k.toFixed(4)}</td><td className="num">{r.lat_mean_s.toFixed(2)}</td></tr>)}</tbody>
            </table>
          ) : <Missing what="The system comparison" cmd="make bench" />}
        </section>
      </div>

      {fin?.slices && (
        <section className="card ar-sec">
          <header className="ar-h"><span className="ar-n">5</span><div><h3>Success by kind of question</h3><p>Darker cells are higher success.</p></div></header>
          <table>
            <thead><tr><th>Slice</th>{Object.keys(Object.values(fin.slices)[0] ?? {}).map((s) => <th key={s} className="num">{s}</th>)}</tr></thead>
            <tbody>{Object.entries(fin.slices).map(([slice, row]) => (
              <tr key={slice}><td>{slice}</td>{Object.values(row).map((v, i) => (
                <td key={i} className="num" style={{ background: `rgba(111,240,192,${(v * 0.28).toFixed(2)})` }}>{pct(v)}</td>))}</tr>
            ))}</tbody>
          </table>
        </section>
      )}
      {fin?.ablations && (
        <section className="card ar-sec">
          <header className="ar-h"><span className="ar-n">6</span><div><h3>Take one part away</h3><p>Each row removes one component, to show what it contributes.</p></div></header>
          <table>
            <thead><tr><th>Variant</th><th className="num">Success</th><th className="num">$ / 1k</th><th className="num">Mean s</th><th>What it shows</th></tr></thead>
            <tbody>{fin.ablations.map((a) => <tr key={a.name}><td>{a.name}</td><td className="num">{pct(a.success, 1)}</td>
              <td className="num">{a.cost_per_1k.toFixed(4)}</td><td className="num">{a.lat_mean_s.toFixed(2)}</td><td className="small">{a.note}</td></tr>)}</tbody>
          </table>
        </section>
      )}
    </Reveal>
  );
}
