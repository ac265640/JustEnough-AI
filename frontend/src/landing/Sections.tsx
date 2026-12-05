import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { gsap } from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import { GATE, HEADLINE, ORACLE, PROVIDERS, ROUTES, TEST } from "./data";
import { Count, Magnet, ReadAlong, Rotating, Split, onSpot, reduced } from "./bits";
import { Aurora } from "./Aurora";
import { Circled, Clip, Doodle, HandNote, Hi, Stamp, Tape, Under, roughEllipse } from "../bits/Scribble";

gsap.registerPlugin(ScrollTrigger);

const GH = "https://github.com/ac265640/JustEnough-AI";

export function Nav() {
  const bar = useRef<HTMLDivElement>(null);
  const [solid, setSolid] = useState(false);
  useEffect(() => {
    const st = ScrollTrigger.create({ start: 0, end: "max", onUpdate: (s) => { if (bar.current) bar.current.style.transform = `scaleX(${s.progress})`; setSolid(s.scroll() > 40); } });
    return () => st.kill();
  }, []);
  return (
    <header className={`nav ${solid ? "is-solid" : ""}`}>
      <a className="nav__logo" href="#top" aria-label="JustEnough, back to top"><Logo /><span>JustEnough</span></a>
      <nav className="nav__links" aria-label="Sections">
        <a href="#problem">Problem</a><a href="#how">How it works</a><a href="#guarantee">Guarantee</a><a href="#proof">Benchmark</a>
      </nav>
      <div className="nav__act">
        <a className="nav__gh" href={GH}>GitHub</a>
        <Magnet strength={0.2}><a className="btn btn--mint btn--sm" href="/app.html#command">Open the console</a></Magnet>
      </div>
      <div className="nav__progress" ref={bar} />
    </header>
  );
}

export function Logo() {
  return (
    <svg className="logo" viewBox="0 0 28 28" aria-hidden="true">
      <rect x="3" y="5" width="22" height="4" rx="2" fill="#2a3a37" />
      <rect x="3" y="12" width="14" height="4" rx="2" fill="#6ff0c0" />
      <rect x="3" y="19" width="8" height="4" rx="2" fill="#2a3a37" />
    </svg>
  );
}

export function Hero() {
  const root = useRef<HTMLElement>(null);
  useLayoutEffect(() => {
    if (reduced()) return;
    const ctx = gsap.context(() => {
      gsap.from(".hero__badge, .hero__lead, .hero__cta, .hero__stats > div", { y: 24, opacity: 0, duration: 1, ease: "expo.out", stagger: 0.08, delay: 0.55 });
      gsap.to(".hero__inner", { yPercent: -18, opacity: 0.2, ease: "none", scrollTrigger: { trigger: root.current, start: "top top", end: "bottom top", scrub: true } });
      gsap.to(".aurora", { opacity: 0.35, ease: "none", scrollTrigger: { trigger: root.current, start: "top top", end: "bottom top", scrub: true } });
    }, root);
    return () => ctx.revert();
  }, []);
  return (
    <section className="hero" id="top" ref={root}>
      <Aurora />
      <div className="hero__inner">
        <a className="hero__badge" href="#proof"><span className="pulse" />SNH'26 · an OpenAI-compatible AI gateway</a>
        <Split as="h1" className="hero__h1" onScroll={false} delay={0.1} stagger={0.016}>
          Every AI request gets <em>just enough</em> compute.
        </Split>
        <p className="hero__lead">
          JustEnough sends each request to the cheapest route that can answer it:{" "}
          <Rotating className="hero__rot" words={["a calculator", "a 1.7B model on your laptop", "a database lookup", "Gemma 4 26B", "GPT-OSS 120B with a verifier"]} />
          <br />then checks the answer against an error rate it promises, and repairs it when it falls short.
        </p>
        <div className="hero__cta">
          <Magnet><a className="btn btn--mint" href="/app.html#command">Try the live console <Arrow /></a></Magnet>
          <Magnet strength={0.18}><a className="btn btn--ghost" href="#problem">See the problem</a></Magnet>
          <HandNote arrow="left" tilt={-4} className="hero__note">it's live, go break it</HandNote>
        </div>
        <div className="hero__stats">
          <div><b><Circled seed={7}><Count to={TEST.cheaper} format={(v) => `${Math.round(v)}%`} /></Circled></b><span>cheaper than the maximum pipeline</span></div>
          <div><b><Count to={TEST.success} format={(v) => `${v.toFixed(1)}%`} /></b><span>correct, vs {TEST.maxSuccess}% for the maximum</span></div>
          <div><b><Count to={TEST.local} format={(v) => `${Math.round(v)}`} /><i>/{TEST.n}</i></b><span>questions answered without a cloud model</span></div>
          <div><b><Count to={0} format={() => "$0"} /><Doodle kind="check" color="mint" className="hero__check" /></b><span>actual bill: free tiers and local models</span></div>
        </div>
        <p className="hero__src hand-font">final benchmark: {TEST.n} held-out test questions, live through the gateway</p>
      </div>
      <a className="hero__scroll" href="#problem" aria-label="Scroll to the problem"><span /></a>
    </section>
  );
}

export function Arrow() {
  return <svg className="arrow" viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8h9m-4-4 4 4-4 4" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" /></svg>;
}

export function Statement() {
  return (
    <section className="statement">
      <div className="statement__sheet paper paper--ruled">
        <Clip className="statement__clip" />
        <ReadAlong className="statement__p" text="A fixed pipeline makes one choice for a million different questions. JustEnough makes the choice per request, in a tenth of a millisecond, and then proves it was good enough before your user sees a word."
          mark={(w) => (/^(per|request,)$/.test(w) ? "hi hi-amber" : w === "proves" ? "hi hi-mint" : undefined)} />
        <p className="statement__sig hand-font">the whole idea, in one sentence <Doodle kind="squiggle" color="coral" className="statement__dood" /></p>
      </div>
    </section>
  );
}

export function Guarantee() {
  const [i, setI] = useState(2);
  const g = GATE[i];
  const needle = useRef<SVGLineElement>(null);
  const ang = useRef({ a: 0 });
  useEffect(() => {
    const el = needle.current;
    if (!el) return;
    const to = (g.tau ?? 1) * Math.PI; // 0 = left (τ 0), π = right (τ 1)
    const set = () => { const a = ang.current.a; el.setAttribute("x2", String(160 - Math.cos(a) * 112)); el.setAttribute("y2", String(160 - Math.sin(a) * 112)); };
    const tw = gsap.to(ang.current, { a: to, duration: reduced() ? 0 : 1.1, ease: "elastic.out(1, 0.55)", onUpdate: set, onComplete: set });
    return () => { tw.kill(); };
  }, [i]);
  return (
    <section className="guar" id="guarantee">
      <div className="guar__copy">
        <Split className="sec-title">You set the error rate. The gate keeps it.</Split>
        <p className="lead">Pick α, the share of wrong answers you can tolerate among the ones the gateway certifies. Learn-then-Test picks the confidence threshold τ on one half of the calibration data and we measure the result on the other half, <Hi color="amber">which it never saw.</Hi></p>
        <div className="guar__pick" role="radiogroup" aria-label="Target error α">
          {GATE.map((x, k) => (
            <button key={x.alpha} role="radio" aria-checked={k === i} className={k === i ? "is-on" : ""} onClick={() => setI(k)}>α {x.alpha.toFixed(2)}</button>
          ))}
        </div>
        <HandNote arrow="up" tilt={-3} className="guar__note">try 0.05: watch it refuse</HandNote>
        <p className="guar__src">Offline replay: gate fitted on 141 calibration questions, measured on 141 held-out questions, δ = 0.1.</p>
      </div>
      <div className="guar__card" onPointerMove={onSpot}>
        <Tape className="tape--tl" />
        <Stamp key={g.alpha} tone={g.certified ? "mint" : "coral"} className="guar__stamp">{g.certified ? "certified" : "refused"}</Stamp>
        <svg viewBox="0 0 320 190" className="guar__dial" aria-hidden="true">
          <defs><linearGradient id="dialG" x1="0" x2="1"><stop offset="0" stopColor="#ff7a6b" /><stop offset=".55" stopColor="#ffb84d" /><stop offset="1" stopColor="#6ff0c0" /></linearGradient></defs>
          <path d="M30 160 A130 130 0 0 1 290 160" fill="none" stroke="#1b2428" strokeWidth="18" strokeLinecap="round" />
          <path d="M30 160 A130 130 0 0 1 290 160" fill="none" stroke="url(#dialG)" strokeWidth="18" strokeLinecap="round" opacity=".85" />
          <line ref={needle} x1="160" y1="160" x2="48" y2="160" stroke="#eef3f1" strokeWidth="3.5" strokeLinecap="round" />
          <circle cx="160" cy="160" r="9" fill="#eef3f1" />
          <text x="160" y="120" textAnchor="middle" className="dial-v">τ {g.tau.toFixed(2)}</text>
          <text x="30" y="184" className="dial-t">τ 0</text><text x="290" y="184" textAnchor="end" className="dial-t">τ 1</text>
        </svg>
        {g.certified ? (
          <div className="guar__nums">
            <div><span>Threshold τ</span><b className="num">{g.tau.toFixed(3)}</b></div>
            <div><span>Error among accepted, held out</span><b className="num mint">{g.err!.toFixed(1)}%</b><em>target ≤ {(g.alpha * 100).toFixed(0)}%</em></div>
            <div><span>Answers certified</span><b className="num">{g.cov.toFixed(1)}%</b><i className="bar"><i style={{ width: `${g.cov}%` }} /></i></div>
          </div>
        ) : (
          <div className="guar__refuse">
            <b>Not certified.</b>
            <p>On this data the gate cannot promise an error rate of {(g.alpha * 100).toFixed(0)}% with 90% confidence, so it says so and certifies nothing, instead of pretending. Raise α, or let it abstain.</p>
          </div>
        )}
      </div>
    </section>
  );
}

export function Proof() {
  const root = useRef<HTMLElement>(null);
  // Pareto plot: x = cost per 1k ($0 to $1.75), y = success (40% to 100%)
  const W = 640, H = 420, pad = { l: 56, r: 24, t: 24, b: 48 };
  const X = (c: number) => pad.l + (c / 1.75) * (W - pad.l - pad.r);
  const Y = (s: number) => pad.t + (1 - (s - 40) / 60) * (H - pad.t - pad.b);
  useLayoutEffect(() => {
    if (reduced()) return;
    const ctx = gsap.context(() => {
      const tl = gsap.timeline({ scrollTrigger: { trigger: ".proof__plot", start: "top 75%", once: true } });
      tl.from(".pt", { scale: 0, transformOrigin: "center", opacity: 0, duration: 0.6, ease: "back.out(2)", stagger: 0.07 })
        .from(".pt-l", { opacity: 0, x: -6, duration: 0.4, stagger: 0.05 }, "-=0.4")
        .fromTo(".pt-gap", { strokeDashoffset: 400 }, { strokeDashoffset: 0, duration: 1, ease: "power2.inOut" }, "-=0.2");
      gsap.from(".bar-row i i", { width: 0, duration: 1.2, ease: "expo.out", stagger: 0.06, scrollTrigger: { trigger: ".proof__bars", start: "top 80%", once: true } });
    }, root);
    return () => ctx.revert();
  }, []);
  const max = ROUTES[1], je = ROUTES[0];
  return (
    <section className="proof" id="proof" ref={root}>
      <div className="proof__head">
        <Split className="sec-title">More correct than the maximum pipeline, at {100 - TEST.cheaper}% of its cost.</Split>
        <p className="lead">The same {TEST.n} held-out test questions, run live through every fixed route and through the JustEnough gateway. Costs are equivalent costs at each provider's paid rate; <Under color="amber">the actual bill was $0.</Under></p>
      </div>
      <div className="proof__grid">
        <div className="proof__plot card" onPointerMove={onSpot}>
          <HandNote arrow="down-left" tilt={-4} className="proof__note" style={{ left: `${(X(je.cost) / W) * 100 + 3}%`, bottom: `${100 - (Y(je.success) / H) * 100 + 4}%` }}>more right, a third of the bill</HandNote>
          <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Success against cost per 1,000 requests for seven systems; JustEnough sits above and left of the maximum pipeline.">
            {[40, 50, 60, 70, 80, 90, 100].map((s) => (
              <g key={s}><line x1={pad.l} x2={W - pad.r} y1={Y(s)} y2={Y(s)} className="grid" /><text x={pad.l - 10} y={Y(s) + 4} textAnchor="end" className="ax">{s}%</text></g>
            ))}
            {[0, 0.5, 1, 1.5].map((c) => <text key={c} x={X(c)} y={H - 18} textAnchor="middle" className="ax">${c.toFixed(2)}</text>)}
            <text x={W - pad.r} y={H - 2} textAnchor="end" className="ax">cost per 1,000 requests →</text>
            <line x1={X(0)} x2={W - pad.r} y1={Y(ORACLE.success)} y2={Y(ORACLE.success)} className="oracle" />
            <text x={X(1.75) - 4} y={Y(ORACLE.success) - 8} textAnchor="end" className="ax">oracle ceiling, {ORACLE.success}%</text>
            <path d={`M${X(max.cost)},${Y(max.success)} L${X(je.cost) + 12},${Y(max.success)}`} className="pt-gap" strokeDasharray="400" />
            <text x={(X(max.cost) + X(je.cost)) / 2} y={Y(max.success) + 20} textAnchor="middle" className="gap-t">−{TEST.cheaper}% cost</text>
            {ROUTES.map((r) => (
              <g key={r.short}>
                {r.ours && <circle cx={X(r.cost)} cy={Y(r.success)} r="20" className="pt-ring" />}
                {r.ours && <path d={roughEllipse(11)} transform={`translate(${X(r.cost) - 34},${Y(r.success) - 26}) scale(0.68,0.52)`} className="pt-scrawl" pathLength={1} />}
                <circle cx={X(r.cost)} cy={Y(r.success)} r={r.ours ? 8 : 5.5} className={`pt ${r.ours ? "ours" : ""}`} />
                <text x={X(r.cost) + (r.cost > 1.2 ? -12 : 12)} y={Y(r.success) + (r.short === "Max-Local" ? 18 : -10)} textAnchor={r.cost > 1.2 ? "end" : "start"} className={`pt-l ${r.ours ? "ours" : ""}`}>{r.short}</text>
              </g>
            ))}
          </svg>
        </div>
        <div className="proof__bars card" onPointerMove={onSpot}>
          <Tape className="tape--tr" />
          <div className="bars-h"><span>Route</span><span>Correct</span><span>$ / 1k</span><span>Latency</span></div>
          {ROUTES.map((r) => (
            <div key={r.short} className={`bar-row ${r.ours ? "ours" : ""}`}>
              <span className="bar-n">{r.name}</span>
              <span className="bar-v"><i><i style={{ width: `${r.success}%` }} /></i><b className="num">{r.success.toFixed(1)}%</b></span>
              <span className="num">${r.cost.toFixed(2)}</span>
              <span className="num">{r.latency.toFixed(2)} s</span>
            </div>
          ))}
          <p className="small">Mean latency, live on the test run. Confidence scorer: AUC {HEADLINE.auc}, calibration error {HEADLINE.ece}.</p>
        </div>
      </div>
    </section>
  );
}

export function Stack() {
  const code = useRef<HTMLPreElement>(null);
  useLayoutEffect(() => {
    if (reduced()) return;
    const el = code.current!;
    const lines = el.querySelectorAll(".ln");
    const tw = gsap.from(lines, { opacity: 0, x: -10, duration: 0.4, stagger: 0.12, ease: "power2.out", scrollTrigger: { trigger: el, start: "top 80%", once: true } });
    return () => { tw.scrollTrigger?.kill(); tw.kill(); };
  }, []);
  return (
    <section className="stack" id="stack">
      <div className="stack__head">
        <Split className="sec-title">Change one line. Keep your OpenAI client.</Split>
      </div>
      <div className="stack__grid">
        <div className="code-wrap">
        <HandNote arrow="down-left" tilt={-4} className="code__note">the only line that changes</HandNote>
        <Clip className="code__clip" />
        <pre className="code card" ref={code} onPointerMove={onSpot}><code>
          <span className="ln"><span className="k">from</span> openai <span className="k">import</span> OpenAI</span>
          <span className="ln"> </span>
          <span className="ln hl">client = <span className="f">OpenAI</span>(base_url=<span className="s">"http://localhost:8000/v1"</span>)</span>
          <span className="ln">r = client.chat.completions.<span className="f">create</span>(</span>
          <span className="ln">    model=<span className="s">"justenough"</span>,</span>
          <span className="ln">    messages=[{"{"}<span className="s">"role"</span>: <span className="s">"user"</span>, <span className="s">"content"</span>: q{"}"}],</span>
          <span className="ln">    extra_body={"{"}<span className="s">"x_justenough"</span>: {"{"}<span className="s">"alpha"</span>: <span className="n">0.10</span>{"}"}{"}"})</span>
          <span className="ln c"># r.x_justenough: route, p_correct, τ, cost, trace</span>
        </code></pre>
        </div>
        <div className="stack__prov">
          {PROVIDERS.map((p) => (
            <div key={p.name} className="prov card" onPointerMove={onSpot}>
              <img src={p.icon} alt="" width="28" height="28" />
              <div><b>{p.name}</b><span>{p.what}</span></div>
              <em>{p.where}</em>
            </div>
          ))}
          <p className="small"><Hi color="mint">Each cloud role is a failover chain</Hi> across these providers that ends on a local model. <Under color="coral">OpenAI is not used</Under>: it has no free tier.</p>
        </div>
      </div>
      <Marquee />
    </section>
  );
}

function Marquee() {
  const items = ["Learn-then-Test gate", "diagnosis-driven repair", "privacy mode keeps card numbers local", "bandit learning under drift", "per-request trace", "four-provider failover", "conservative answer cache", "OpenAI-compatible"];
  const row = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    if (reduced()) return;
    const el = row.current!;
    const tw = gsap.to(el, { xPercent: -50, duration: 40, ease: "none", repeat: -1 });
    const st = ScrollTrigger.create({ trigger: el, start: "top bottom", end: "bottom top", onUpdate: (s) => { tw.timeScale(1 + Math.min(6, Math.abs(s.getVelocity()) / 300)); gsap.to(tw, { timeScale: 1, duration: 1, overwrite: true }); } });
    return () => { tw.kill(); st.kill(); };
  }, []);
  return (
    <div className="marquee" aria-hidden="true">
      <div className="marquee__row" ref={row}>
        {[...items, ...items].map((t, i) => <span key={i}>{t}<svg className="mq-dot" viewBox="0 0 10 10" aria-hidden="true"><circle cx="5" cy="5" r="4" /></svg></span>)}
      </div>
    </div>
  );
}

export function Close() {
  return (
    <section className="close">
      <Aurora stops={["#2b6cff", "#6ff0c0", "#0a7f6a"]} amplitude={0.9} className="aurora--close" />
      <div className="close__inner">
        <Split as="h2" className="close__h">Stop paying for the biggest model on every request.</Split>
        <p className="lead">Run it on your laptop with free-tier keys. <Hi color="mint">Every route, score and cent is traced.</Hi></p>
        <Doodle kind="spark" color="amber" className="close__d1" /><Doodle kind="star" color="mint" className="close__d2" />
        <div className="hero__cta">
          <Magnet><a className="btn btn--mint btn--lg" href="/app.html#command">Open the live console <Arrow /></a></Magnet>
          <Magnet strength={0.18}><a className="btn btn--ghost btn--lg" href={GH}>Read the code</a></Magnet>
        </div>
      </div>
      <footer className="foot">
        <span><Logo /> JustEnough AI · built for SNH'26</span>
        <span>Models: Qwen3 1.7B and 4B, Llama 3.2 3B (local), Gemma 4 26B and 31B, GPT-OSS 120B and 20B, Cohere Command A. Product names are trademarks of their owners.</span>
      </footer>
    </section>
  );
}
