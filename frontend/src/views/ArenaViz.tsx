import { useEffect, useRef, useState } from "react";
import { gsap } from "gsap";
import { pct } from "../api";
import { Stamp, roughEllipse } from "../bits/Scribble";

// Interactive charts for the Benchmark Arena. Data comes straight from the run reports.

export type Pt = { name: string; success: number; cost: number; lat?: number };

function explain(name: string): string {
  const n = name.toLowerCase();
  if (n.startsWith("justenough")) return "Plans a route per request, gates the answer and repairs it at the margin.";
  if (/^(fixed-)?max-local/.test(n)) return "The maximum pipeline using only models on the laptop.";
  if (/^(fixed-)?max/.test(n)) return "Every request takes retrieval, GPT-OSS 120B and a verifier: the safe, expensive default.";
  if (n.startsWith("oracle")) return "Not a system: the cheapest route that was right, picked with hindsight. The ceiling.";
  if (n.startsWith("heuristic")) return "Keyword rules: tools for maths, retrieval for docs, the small model otherwise.";
  if (n.includes("fixed-s")) return "Always Qwen3 1.7B on the laptop.";
  if (n.includes("fixed-l")) return "Always GPT-OSS 120B, no retrieval.";
  if (n.includes("think")) return "Always Gemma 4 26B with a thinking budget.";
  if (n.includes("rag-m")) return "Retrieval, then Gemma 4 26B.";
  if (n.includes("fixed-m")) return "Always Gemma 4 26B.";
  return "";
}
const short = (n: string) => n.replace(/ \(.*$/, "").replace(": RAG-L + verify", " pipeline").replace(" optimizer", "").replace(" (upper bound)", "");

export function Pareto({ pts }: { pts: Pt[] }) {
  const [hov, setHov] = useState<Pt | null>(null);
  const ref = useRef<SVGSVGElement>(null);
  const W = 720, H = 420, pad = { l: 56, r: 28, t: 24, b: 50 };
  const xMax = Math.max(0.1, ...pts.map((p) => p.cost)) * 1.12;
  const X = (c: number) => pad.l + (c / xMax) * (W - pad.l - pad.r);
  const Y = (s: number) => pad.t + (1 - (s - 40) / 60) * (H - pad.t - pad.b);
  const je = pts.find((p) => p.name.startsWith("JustEnough"));
  const mx = pts.find((p) => /^(fixed-)?max(?!-local)/i.test(p.name));
  useEffect(() => {
    if (!ref.current || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const ctx = gsap.context(() => {
      gsap.from(".pz-pt", { scale: 0, transformOrigin: "center", transformBox: "fill-box", duration: 0.6, ease: "back.out(2)", stagger: 0.06 });
      gsap.fromTo(".pz-gap", { strokeDashoffset: 600 }, { strokeDashoffset: 0, duration: 1.2, delay: 0.6, ease: "power2.inOut" });
    }, ref);
    return () => ctx.revert();
  }, [pts.length]);
  const ticks = [0, xMax / 4, xMax / 2, (3 * xMax) / 4];
  return (
    <div className="pz">
      <svg ref={ref} viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Success against cost per 1,000 requests for every route">
        {[40, 50, 60, 70, 80, 90, 100].map((s) => (
          <g key={s}><line x1={pad.l} x2={W - pad.r} y1={Y(s)} y2={Y(s)} className="pz-grid" /><text x={pad.l - 10} y={Y(s) + 4} textAnchor="end" className="pz-ax">{s}%</text></g>
        ))}
        {ticks.map((c) => <text key={c} x={X(c)} y={H - 22} textAnchor="middle" className="pz-ax">${c.toFixed(2)}</text>)}
        <text x={W - pad.r} y={H - 4} textAnchor="end" className="pz-ax">cost per 1,000 requests →</text>
        <text x={pad.l} y={14} className="pz-ax">↑ answered correctly</text>
        <rect x={pad.l} y={Y(100)} width={je ? X(je.cost) - pad.l : 0} height={je ? Y(je.success) - Y(100) : 0} className="pz-better" />
        {je && <text x={pad.l + 8} y={Y(100) + 16} className="pz-ax pz-better-t">better and cheaper than JustEnough</text>}
        {je && mx && <><path d={`M${X(mx.cost)},${Y(mx.success)} L${X(je.cost) + 12},${Y(mx.success)}`} className="pz-gap" strokeDasharray="600" />
          <text x={(X(mx.cost) + X(je.cost)) / 2} y={Y(mx.success) + 20} textAnchor="middle" className="pz-gap-t">−{Math.round((1 - je.cost / mx.cost) * 100)}% cost, +{(je.success - mx.success).toFixed(1)} pts</text></>}
        {pts.map((p) => {
          const ours = p.name.startsWith("JustEnough"), orc = p.name.startsWith("Oracle");
          const on = hov?.name === p.name;
          return (
            <g key={p.name} className={`pz-g ${on ? "is-on" : ""}`} onPointerEnter={() => setHov(p)} onPointerLeave={() => setHov(null)} onFocus={() => setHov(p)} onBlur={() => setHov(null)} tabIndex={0} aria-label={`${short(p.name)}: ${p.success.toFixed(1)}% at $${p.cost.toFixed(3)} per 1,000`}>
              <circle cx={X(p.cost)} cy={Y(p.success)} r="18" fill="transparent" />
              {ours && <circle cx={X(p.cost)} cy={Y(p.success)} r="20" className="pz-ring" />}
              {ours && <><path d={roughEllipse(13)} transform={`translate(${X(p.cost) - 36},${Y(p.success) - 30}) scale(0.72,0.6)`} className="pz-scrawl" pathLength={1} />
                <text x={X(p.cost) - 44} y={Y(p.success) + 44} textAnchor="end" className="pz-hand">that's us ↗</text></>}
              <circle cx={X(p.cost)} cy={Y(p.success)} r={ours ? 8 : 6} className={`pz-pt ${ours ? "ours" : ""} ${orc ? "orc" : ""}`} />
              {(ours || orc || p === mx || on) && <text x={X(p.cost) + (p.cost > xMax * 0.7 ? -14 : 14)} y={Y(p.success) - 10} textAnchor={p.cost > xMax * 0.7 ? "end" : "start"} className={`pz-l ${ours ? "ours" : ""}`}>{short(p.name)}</text>}
            </g>
          );
        })}
      </svg>
      <div className={`pz-tip ${hov ? "is-on" : ""}`} style={hov ? { left: `${(X(hov.cost) / W) * 100}%`, top: `${(Y(hov.success) / H) * 100}%` } : undefined}>
        {hov && <><b>{short(hov.name)}</b><span className="num">{hov.success.toFixed(1)}% correct · ${hov.cost.toFixed(3)} / 1k{hov.lat !== undefined ? ` · ${hov.lat.toFixed(2)} s` : ""}</span><p>{explain(hov.name)}</p></>}
      </div>
    </div>
  );
}

export type V = { alpha: number; tau: number; certified: boolean; heldout_risk_accepted: number | null; heldout_coverage: number };
export type Bin = { mean_p: number; frac_correct: number; n: number };

export function GateExplorer({ validity, curve, gates }: { validity: V[]; curve: Bin[]; gates?: Record<string, Gate> }) {
  const [i, setI] = useState(Math.max(0, validity.findIndex((v) => v.alpha === 0.1)));
  const v = validity[i];
  const ok = v.certified && v.heldout_risk_accepted !== null && !Number.isNaN(v.heldout_risk_accepted);
  const W = 520, H = 340, pad = { l: 44, r: 16, t: 16, b: 40 };
  const X = (p: number) => pad.l + p * (W - pad.l - pad.r);
  const Y = (p: number) => pad.t + (1 - p) * (H - pad.t - pad.b);
  const nMax = Math.max(...curve.map((b) => b.n));
  const tauX = useRef<SVGGElement>(null);
  useEffect(() => { if (tauX.current) gsap.to(tauX.current, { x: X(v.certified ? v.tau : 1) - X(0), duration: 0.8, ease: "expo.out" }); }, [i]);
  const cut = v.certified ? v.tau : 2;
  return (
    <div className="gx">
      <div className="gx__ctl">
        <label>Target error among certified answers, α <b className="num">{(v.alpha * 100).toFixed(0)}%</b></label>
        <input type="range" min={0} max={validity.length - 1} step={1} value={i} onChange={(e) => setI(+e.target.value)} aria-label="Target error alpha"
          style={{ ["--fill" as string]: `${(i / (validity.length - 1)) * 100}%` }} />
        <div className="gx__ticks">{validity.map((x, k) => <button key={x.alpha} className={k === i ? "is-on" : ""} onClick={() => setI(k)}>{x.alpha}</button>)}</div>
        <Stamp key={v.alpha} tone={v.certified ? "mint" : "coral"} className="gx__stamp">{v.certified ? "certified" : "refused"}</Stamp>
        <div className="gx__nums">
          <div><span>Threshold τ</span><b className="num">{v.certified ? v.tau.toFixed(3) : "—"}</b></div>
          <div><span>Measured error, held out</span><b className={`num ${ok ? (v.heldout_risk_accepted! <= v.alpha ? "mint" : "bad") : ""}`}>{ok ? pct(v.heldout_risk_accepted!, 1) : "—"}</b></div>
          <div><span>Answers certified</span><b className="num">{pct(v.heldout_coverage, 1)}</b></div>
        </div>
        <p className="gx__say">{!v.certified
          ? <>At α {v.alpha} the data cannot support the promise with 90% confidence, so the gate <b>certifies nothing</b> instead of guessing. That refusal is the guarantee working.</>
          : <>The gate certifies answers the scorer rates at <b>{v.tau.toFixed(2)}</b> or higher. On held-out questions it certified {pct(v.heldout_coverage, 0)} of them, and {ok ? <b className="mint">{pct(v.heldout_risk_accepted!, 1)}</b> : "—"} of those were wrong, against a target of {(v.alpha * 100).toFixed(0)}%.</>}</p>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="gx__svg" role="img" aria-label="Reliability diagram: predicted probability against observed accuracy, with the gate threshold">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}><line x1={X(0)} x2={X(1)} y1={Y(t)} y2={Y(t)} className="pz-grid" /><text x={X(0) - 8} y={Y(t) + 4} textAnchor="end" className="pz-ax">{t}</text>
            <text x={X(t)} y={H - 20} textAnchor="middle" className="pz-ax">{t}</text></g>
        ))}
        <text x={X(1)} y={H - 4} textAnchor="end" className="pz-ax">scorer's predicted chance of being right →</text>
        <line x1={X(0)} y1={Y(0)} x2={X(1)} y2={Y(1)} className="gx-diag" />
        <g ref={tauX}><rect x={X(0)} y={Y(1)} width={X(1) - X(0)} height={Y(0) - Y(1)} className="gx-acc" /><line x1={X(0)} x2={X(0)} y1={Y(1)} y2={Y(0)} className="gx-tau" /><text x={X(0) + (v.certified && v.tau > 0.7 ? -8 : 8)} y={Y(1) + 14} textAnchor={v.certified && v.tau > 0.7 ? "end" : "start"} className="gx-tau-t">τ{v.certified ? ` ${v.tau.toFixed(2)}` : " not certified"}</text></g>
        <path d={curve.map((b, k) => `${k ? "L" : "M"}${X(b.mean_p)},${Y(b.frac_correct)}`).join(" ")} className="gx-line" />
        {curve.map((b) => (
          <circle key={b.mean_p} cx={X(b.mean_p)} cy={Y(b.frac_correct)} r={3 + 9 * Math.sqrt(b.n / nMax)} className={`gx-bin ${b.mean_p >= cut ? "is-acc" : ""}`}>
            <title>{`${b.n} answers rated ${b.mean_p.toFixed(2)}: ${pct(b.frac_correct)} were right`}</title>
          </circle>
        ))}
      </svg>
      {gates?.[String(v.alpha)] && (
        <div className="gx__ltt">
          <h4>How production picks τ for α {v.alpha}</h4>
          <LttPath gate={gates[String(v.alpha)]} alpha={v.alpha} total={Math.max(...Object.values(gates).flatMap((g) => g.path.map((s) => s.n_accepted)))} />
        </div>
      )}
    </div>
  );
}

export function ScorerBars({ scorers }: { scorers: { scorer: string; auc: number; ece: number }[] }) {
  return (
    <div className="sb">
      {scorers.map((s, k) => (
        <div key={s.scorer} className={`sb__r ${k === 0 ? "is-ours" : ""}`}>
          <span>{s.scorer.replace(/^Raw /, "").replace(/ alone \(where present\)/, " alone").replace("prob_mean", "model's own token confidence").replace("verifier_score", "verifier's score").replace("claim_support_ratio", "claims supported by docs").replace("top1_score", "best retrieval match")}</span>
          <i><i style={{ width: `${Math.max(0, (s.auc - 0.5) / 0.5) * 100}%` }} /></i>
          <b className="num">{s.auc.toFixed(3)}</b>
        </div>
      ))}
      <p className="small muted">AUC above 0.5 means the score separates right answers from wrong ones; 1.0 would be perfect. Raw signals alone, such as a verifier's score, barely beat a coin flip; fused, they reach {scorers[0]?.auc.toFixed(3)}. Calibration keeps that ranking and makes the number honest: when it says 0.8, about 80% are right (ECE {scorers[0]?.ece.toFixed(3)}).</p>
    </div>
  );
}

export type Gate = { delta: number; tau: number; certified: boolean; path: { tau: number; n_accepted: number; errors: number; p_value: number }[] };

/** Learn-then-Test walks τ down from 1 and stops at the first step whose p-value is above δ. */
export function LttPath({ gate, alpha, total }: { gate: Gate; alpha: number; total: number }) {
  const W = 1000, H = 200, pad = { l: 44, r: 12, t: 14, b: 38 };
  // same count-only skip rule as justenough/controller/gate.py
  const floor = Math.max(Math.ceil(Math.log(gate.delta) / Math.log(1 - alpha)), 30, Math.ceil(0.25 * total));
  const steps = gate.path;
  const bw = (W - pad.l - pad.r) / Math.max(steps.length, 1);
  const Y = (p: number) => pad.t + (1 - Math.min(1, p)) * (H - pad.t - pad.b);
  const ref = useRef<SVGSVGElement>(null);
  useEffect(() => {
    if (!ref.current || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const ctx = gsap.context(() => gsap.from(".lp-bar", { scaleY: 0, transformOrigin: "bottom", transformBox: "fill-box", duration: 0.5, stagger: 0.035, ease: "power3.out" }), ref);
    return () => ctx.revert();
  }, [alpha]);
  return (
    <div className="lp">
      <svg ref={ref} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Learn-then-Test path for alpha ${alpha}`}>
        {[0, 0.5, 1].map((t) => <g key={t}><line x1={pad.l} x2={W - pad.r} y1={Y(t)} y2={Y(t)} className="pz-grid" /><text x={pad.l - 8} y={Y(t) + 4} textAnchor="end" className="pz-ax">{t}</text></g>)}
        {steps.map((s, k) => {
          const skip = s.n_accepted < floor;
          const pass = !skip && s.p_value <= gate.delta;
          return (
            <g key={s.tau}>
              <rect x={pad.l + k * bw + bw * 0.18} y={Y(s.p_value)} width={bw * 0.64} height={Math.max(1.5, Y(0) - Y(s.p_value))} rx="3" className={`lp-bar ${skip ? "skip" : pass ? "pass" : "fail"}`}>
                <title>{`τ ${s.tau}: ${s.n_accepted} answers pass, ${s.errors} wrong` + (skip ? ` → skipped: under ${floor} answers is too few to count as evidence` : `, p-value ${s.p_value.toPrecision(2)} → ${pass ? "proven, keep loosening" : "not provable, stop here"}`)}</title>
              </rect>
              {(steps.length <= 16 || k % Math.ceil(steps.length / 14) === 0 || k === steps.length - 1) && <text x={pad.l + k * bw + bw / 2} y={H - 20} textAnchor="middle" className="pz-ax">{s.tau}</text>}
            </g>
          );
        })}
        <line x1={pad.l} x2={W - pad.r} y1={Y(gate.delta)} y2={Y(gate.delta)} className="lp-delta" />
        <text x={pad.l + 6} y={Y(gate.delta) - 6} className="lp-delta-t">δ = {gate.delta}: below this line the error bound is proven</text>
        <text x={W - pad.r} y={H - 4} textAnchor="end" className="pz-ax">threshold τ tried, from strict to loose →</text>
        <text x={pad.l} y={10} className="pz-ax">p-value</text>
      </svg>
      <p className="small muted">{gate.certified
        ? <>On all {total} calibration answers, the test loosens τ one step at a time. Grey steps pass too few answers to count as evidence and are skipped; each <span className="mint">mint</span> step proves error under {Math.round(alpha * 100)}%; the first <span className="bad">coral</span> step cannot, so the walk stops and production keeps <b className="mint">τ {gate.tau}</b>. Hover a bar for its counts.</>
        : <>Even the strictest threshold could not prove error under α {alpha}, so production refuses to certify at this target.</>}</p>
    </div>
  );
}
