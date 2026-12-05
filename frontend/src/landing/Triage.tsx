import { useLayoutEffect, useRef } from "react";
import { gsap } from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import { HEADLINE, MIX } from "./data";
import { reduced } from "./bits";

gsap.registerPlugin(ScrollTrigger);

type Dot = { g: number; seed: number; x0: number; y0: number; a: number; r: number; slot: number; d: number };

const clamp = (v: number, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

/**
 * The problem and the fix, as one pinned scene scrubbed by the scroll.
 * 150 dots are the 150 held-out test questions. First they all pour into the maximum pipeline;
 * then each takes the colour of what it actually needed; then they leave for the route the
 * optimizer chose, and the lanes become a bar chart of the real route mix.
 */
export function Triage() {
  const root = useRef<HTMLElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const costEl = useRef<HTMLSpanElement>(null);
  const succEl = useRef<HTMLSpanElement>(null);
  const capEl = useRef<HTMLSpanElement>(null);

  useLayoutEffect(() => {
    const cv = canvas.current!;
    const ctx = cv.getContext("2d")!;
    let W = 0, H = 0, dpr = 1;
    const dots: Dot[] = [];
    MIX.forEach((m, g) => { for (let k = 0; k < m.n; k++) dots.push({ g, seed: Math.random(), x0: Math.random(), y0: Math.random(), a: Math.random() * Math.PI * 2, r: Math.sqrt(Math.random()), slot: k, d: Math.random() }); });
    // shuffle so the pour is mixed, not sorted
    for (let i = dots.length - 1; i > 0; i--) { const j = (Math.random() * (i + 1)) | 0; [dots[i], dots[j]] = [dots[j], dots[i]]; }
    const steps = Array.from(root.current!.querySelectorAll<HTMLElement>(".tri__step"));
    let progress = reduced() ? 1 : 0;

    const size = () => {
      dpr = Math.min(devicePixelRatio, 2);
      W = cv.clientWidth; H = cv.clientHeight;
      cv.width = W * dpr; cv.height = H * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    const draw = (time: number) => {
      const p = progress;
      const s1 = ease(clamp(p / 0.34)), s2 = ease(clamp((p - 0.38) / 0.2)), s3 = clamp((p - 0.6) / 0.36);
      ctx.clearRect(0, 0, W, H);
      const narrow = W < 560;
      const bigX = W * (narrow ? 0.5 : 0.7), bigY = H * 0.5, bigR = Math.min(W, H) * (narrow ? 0.3 : 0.24);
      const laneH = H / (MIX.length + 0.4);
      const barX = W * (narrow ? 0.05 : 0.36), cell = narrow ? 4.2 : 6.2, rows = narrow ? 3 : 4;
      const t = time / 1000;

      // the big node: the maximum pipeline every request pays for today
      const nodeA = s1 * (1 - ease(clamp(s3 * 1.6)));
      if (nodeA > 0.01) {
        const g = ctx.createRadialGradient(bigX, bigY, bigR * 0.2, bigX, bigY, bigR * 1.5);
        g.addColorStop(0, `rgba(255,122,107,${0.22 * nodeA})`); g.addColorStop(1, "rgba(255,122,107,0)");
        ctx.fillStyle = g; ctx.beginPath(); ctx.arc(bigX, bigY, bigR * 1.5, 0, 7); ctx.fill();
        ctx.strokeStyle = `rgba(255,138,107,${0.55 * nodeA})`; ctx.lineWidth = 1.2; ctx.setLineDash([3, 5]);
        ctx.beginPath(); ctx.arc(bigX, bigY, bigR + 14, t * 0.3, t * 0.3 + Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
        ctx.fillStyle = `rgba(255,214,204,${0.9 * nodeA})`; ctx.font = "500 13px 'JetBrains Mono', monospace"; ctx.textAlign = "center";
        ctx.fillText("retrieval → GPT-OSS 120B → verifier", bigX, bigY + bigR + 40);
      }

      // lane labels for the final state
      if (s3 > 0.05) {
        MIX.forEach((m, k) => {
          const y = laneH * (k + 0.7);
          const a = clamp((s3 - 0.1 - k * 0.05) * 3);
          ctx.globalAlpha = a; ctx.textAlign = "left";
          ctx.fillStyle = "#eef3f1"; ctx.font = `600 ${narrow ? 12 : 15}px 'Host Grotesk', sans-serif`;
          const lx = narrow ? barX : W * 0.02;
          ctx.fillText(m.label, lx, y - (narrow ? 14 : 2));
          if (!narrow) { ctx.fillStyle = "#7f8b90"; ctx.font = "400 13px 'Host Grotesk', sans-serif"; ctx.fillText(m.sub, lx, y + 17); }
          const cols = Math.ceil(m.n / rows);
          ctx.fillStyle = m.color; ctx.font = "600 13px 'JetBrains Mono', monospace";
          ctx.fillText(String(m.n), barX + cols * cell + 12, y + (narrow ? 4 : 6));
          ctx.globalAlpha = 1;
        });
      }

      for (let i = 0; i < dots.length; i++) {
        const d = dots[i], m = MIX[d.g];
        // start: a cloud of incoming requests on the left, drifting
        const cx = W * (narrow ? 0.08 + d.x0 * 0.84 : 0.03 + d.x0 * 0.3) + Math.sin(t * 0.8 + d.a) * 6;
        const cy = H * (narrow ? 0.06 + d.y0 * 0.2 : 0.08 + d.y0 * 0.84) + Math.cos(t * 0.7 + d.a) * 6;
        // middle: packed into the big node, slowly swirling
        const ang = d.a + t * 0.25 * (0.5 + d.seed);
        const bx = bigX + Math.cos(ang) * bigR * d.r, by = bigY + Math.sin(ang) * bigR * d.r;
        // end: a cell in its lane's bar
        const lane = laneH * (d.g + 0.7);
        const col = Math.floor(d.slot / rows), row = d.slot % rows;
        const ex = barX + col * cell + (narrow ? 0 : 0), ey = lane - (rows - 1) * cell / 2 + row * cell + (narrow ? 4 : 0) - 4;
        const l1 = ease(clamp((s1 * 1.35) - d.d * 0.35));
        const l3 = ease(clamp(s3 * 1.5 - d.d * 0.5));
        let x = lerp(cx, bx, l1), y = lerp(cy, by, l1);
        x = lerp(x, ex, l3); y = lerp(y, ey, l3);
        // colour: neutral, then the colour of the need (in the node), kept in the lane
        const k = Math.max(s2, l3);
        ctx.fillStyle = k < 0.02 ? "rgba(206,216,220,.75)" : m.color;
        ctx.globalAlpha = k < 0.02 ? 0.85 : lerp(0.85, 1, k);
        const rad = lerp(2.3, narrow ? 1.7 : 2.4, l3);
        ctx.beginPath(); ctx.arc(x, y, rad, 0, 7); ctx.fill();
      }
      ctx.globalAlpha = 1;

      // the HTML counters follow the same progress
      const cost = lerp(0, HEADLINE.maxCost, s1) + (HEADLINE.cost - HEADLINE.maxCost) * ease(s3);
      const succ = lerp(0, HEADLINE.maxSuccess, s1) + (HEADLINE.success - HEADLINE.maxSuccess) * ease(s3);
      if (costEl.current) costEl.current.textContent = `$${cost.toFixed(2)}`;
      if (succEl.current) succEl.current.textContent = `${succ.toFixed(1)}%`;
      if (capEl.current) capEl.current.textContent = s3 > 0.5 ? "JustEnough, route by route" : s1 > 0.2 ? "Every request on the maximum pipeline" : `${HEADLINE.n} questions waiting`;
      const active = p < 0.36 ? 0 : p < 0.6 ? 1 : 2;
      steps.forEach((s, j) => s.classList.toggle("is-on", j === active));
    };

    size();
    let raf = 0, on = false;
    const loop = (t: number) => { draw(t); if (on) raf = requestAnimationFrame(loop); };
    const st = ScrollTrigger.create({
      trigger: root.current!, start: "top top", end: "+=260%", pin: true, scrub: true,
      onUpdate: (s) => { progress = s.progress; },
      onToggle: (s) => { on = s.isActive; if (on) loop(performance.now()); },
    });
    const io = new IntersectionObserver(([e]) => { const was = on; on = e.isIntersecting; if (on && !was) loop(performance.now()); }, { threshold: 0 });
    io.observe(cv);
    draw(0);
    const ro = new ResizeObserver(() => { size(); draw(performance.now()); });
    ro.observe(cv);
    return () => { st.kill(); io.disconnect(); ro.disconnect(); cancelAnimationFrame(raf); };
  }, []);

  return (
    <section ref={root} className="tri" id="problem" aria-label="The problem, and how JustEnough fixes it">
      <div className="tri__copy">
        <div className="tri__steps">
          <div className="tri__step is-on">
            <h2>Most AI apps send every request to <span className="hi hi-coral">the biggest model.</span></h2>
            <p>One fixed pipeline for everything: retrieval, the strongest model, then a verifier. It is safe, and it is slow and expensive for questions a calculator could answer.</p>
          </div>
          <div className="tri__step">
            <h2>But most questions are <span className="hi hi-amber">not hard.</span></h2>
            <p>Each dot now takes the colour of the route the planner chose for it. Arithmetic, a date, a record lookup, a short fact: almost half of these {HEADLINE.n} questions need nothing from the cloud.</p>
          </div>
          <div className="tri__step">
            <h2>JustEnough gives each one <em>just enough</em>.</h2>
            <p>The planner sends every request to the cheapest route likely to clear your error target. <span className="hi hi-mint">{HEADLINE.local} of the {HEADLINE.n} never left the laptop</span>, and accuracy went up, not down.</p>
          </div>
        </div>
        <div className="tri__meter" aria-live="off">
          <span className="tri__cap" ref={capEl}>{HEADLINE.n} questions waiting</span>
          <div className="tri__nums">
            <div><span className="tri__big num" ref={costEl}>$0.00</span><small>per 1,000 requests</small></div>
            <div><span className="tri__big num mint" ref={succEl}>0.0%</span><small>answered correctly</small></div>
          </div>
        </div>
      </div>
      <canvas ref={canvas} className="tri__canvas" aria-hidden="true" />
      <div className="tri__note hand-font" aria-hidden="true"><svg viewBox="0 0 70 50"><path d="M64 6 C46 10 26 18 10 40 M8 28 L9 42 L22 40" /></svg>each dot is one real question</div>
    </section>
  );
}
