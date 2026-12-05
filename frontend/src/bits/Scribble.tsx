import { ReactNode, useEffect, useRef } from "react";
import "./scribble.css";

// Hand-drawn accents: a note in handwriting with a sketched arrow, and a rubber stamp.
// Used sparingly, the way you would annotate a printout: to point at the one thing that matters.

const ARROWS = {
  // each path starts at the note and ends at the thing it points to
  down: { vb: "0 0 60 80", d: "M30 4 C22 24 40 40 28 72", head: "M18 60 L28 74 L36 58" },
  "down-left": { vb: "0 0 90 70", d: "M84 6 C70 20 48 18 34 34 C24 46 16 54 8 64", head: "M6 50 L7 65 L21 62" },
  "down-right": { vb: "0 0 90 70", d: "M6 6 C20 20 42 18 56 34 C66 46 74 54 82 64", head: "M84 50 L83 65 L69 62" },
  left: { vb: "0 0 90 40", d: "M86 24 C64 30 40 8 8 18", head: "M20 8 L7 18 L19 28" },
  right: { vb: "0 0 90 40", d: "M4 24 C26 30 50 8 82 18", head: "M70 8 L83 18 L71 28" },
  up: { vb: "0 0 60 80", d: "M30 76 C38 56 20 40 32 8", head: "M22 20 L32 6 L40 22" },
} as const;

/** Draws its strokes when it scrolls into view, once. */
function useDraw<T extends Element>() {
  const ref = useRef<T>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) { el.classList.add("is-drawn"); return; }
    const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) { el.classList.add("is-drawn"); io.disconnect(); } }, { threshold: 0.6 });
    io.observe(el);
    return () => io.disconnect();
  }, []);
  return ref;
}

export function HandNote({ children, arrow = "down", tilt = -3, className = "", style }: { children: ReactNode; arrow?: keyof typeof ARROWS; tilt?: number; className?: string; style?: React.CSSProperties }) {
  const ref = useDraw<HTMLDivElement>();
  const a = ARROWS[arrow];
  return (
    <div ref={ref} className={`hand hand--${arrow} ${className}`} style={{ ...style, ["--tilt" as string]: `${tilt}deg` }} aria-hidden="true">
      <span className="hand__t">{children}</span>
      <svg viewBox={a.vb} className="hand__a"><path d={a.d} pathLength={1} /><path d={a.head} pathLength={1} className="hand__head" /></svg>
    </div>
  );
}

/** A rubber stamp. Changing `children` re-stamps it. */
export function Stamp({ children, tone = "mint", className = "" }: { children: ReactNode; tone?: "mint" | "coral"; className?: string }) {
  return (
    <span key={String(children)} className={`stamp stamp--${tone} ${className}`} role="status">
      <svg width="0" height="0" style={{ position: "absolute" }} aria-hidden="true">
        <filter id="stampInk"><feTurbulence type="fractalNoise" baseFrequency="0.9" numOctaves="2" seed="7" /><feDisplacementMap in="SourceGraphic" scale="2.4" /></filter>
      </svg>
      <span className="stamp__in">{children}</span>
    </span>
  );
}

/* ---------- rough shapes ---------- */
function rng(seed: number) { let s = seed >>> 0 || 1; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32); }

/** A hand-drawn ellipse in a 100x100 box: one and a bit turns, wobbling radius, open ends. */
export function roughEllipse(seed = 3, turns = 1.12) {
  const r = rng(seed), n = 40, pts: string[] = [];
  const a0 = -0.6 + r() * 0.4;
  for (let i = 0; i <= n; i++) {
    const t = a0 + (i / n) * Math.PI * 2 * turns;
    const k = 1 + (r() - 0.5) * 0.05 + (i / n) * 0.06;
    pts.push(`${(50 + Math.cos(t) * 48 * k).toFixed(1)},${(50 + Math.sin(t) * 46 * k).toFixed(1)}`);
  }
  return "M" + pts.join(" L");
}
/** A hand-drawn rectangle in a W x H box, corners overshooting a little. */
export function roughRect(w: number, h: number, seed = 5) {
  const r = rng(seed), j = (v: number) => v + (r() - 0.5) * 3;
  const seg = (x1: number, y1: number, x2: number, y2: number) => `M${j(x1)},${j(y1)} Q${j((x1 + x2) / 2)},${j((y1 + y2) / 2)} ${j(x2)},${j(y2)}`;
  return [seg(-4, 2, w + 3, 0), seg(w - 1, -4, w + 1, h + 3), seg(w + 4, h - 1, -2, h + 1), seg(1, h + 4, -1, -3)].join(" ");
}

/** Circles its children in pen, drawn when it scrolls into view. */
export function Circled({ children, color = "amber", seed = 3, className = "" }: { children: ReactNode; color?: "amber" | "mint" | "coral" | "sky"; seed?: number; className?: string }) {
  const ref = useDraw<HTMLSpanElement>();
  return (
    <span ref={ref} className={`circled ink-${color} ${className}`}>
      {children}
      <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><path d={roughEllipse(seed)} pathLength={1} /></svg>
    </span>
  );
}

/** A highlighter swipe behind text. */
export function Hi({ children, color = "amber" }: { children: ReactNode; color?: "amber" | "mint" | "coral" }) {
  const ref = useDraw<HTMLSpanElement>();
  return <span ref={ref} className={`hi hi-${color}`}>{children}</span>;
}

/** A pen underline under text. */
export function Under({ children, color = "amber" }: { children: ReactNode; color?: "amber" | "mint" | "coral" | "sky" }) {
  const ref = useDraw<HTMLSpanElement>();
  return (
    <span ref={ref} className={`under ink-${color}`}>{children}
      <svg viewBox="0 0 300 16" preserveAspectRatio="none" aria-hidden="true"><path d="M3 10 C60 4 120 13 180 7 S262 5 297 9 M30 14 C110 9 190 13 260 11" pathLength={1} /></svg>
    </span>
  );
}

/** A sketched border drawn over its parent (parent must be position: relative). */
export function SketchBorder({ color = "mint", seed = 5 }: { color?: "amber" | "mint" | "coral" | "sky" | "ink"; seed?: number }) {
  const ref = useDraw<SVGSVGElement>();
  return (
    <svg ref={ref} className={`sketch ink-${color}`} viewBox="0 0 400 200" preserveAspectRatio="none" aria-hidden="true">
      <path d={roughRect(400, 200, seed)} pathLength={1} vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

export function Tape({ className = "", style }: { className?: string; style?: React.CSSProperties }) {
  return <i className={`tape ${className}`} style={style} aria-hidden="true" />;
}

/** A binder clip, drawn by hand. */
export function Clip({ className = "" }: { className?: string }) {
  return (
    <svg className={`clip ${className}`} viewBox="0 0 64 70" aria-hidden="true">
      <path d="M12 52 L18 22 L46 22 L52 52 Z" className="clip__body" />
      <path d="M18 22 L22 4 L42 4 L46 22" className="clip__wire" />
      <path d="M22 4 L24 0.5 M42 4 L40 0.5" className="clip__wire" />
      <path d="M16 30 L48 30" className="clip__line" />
    </svg>
  );
}

const DOODLES = {
  star: "M24 4 L29 18 L44 18 L32 27 L37 42 L24 33 L11 42 L16 27 L4 18 L19 18 Z",
  spark: "M24 4 C25 16 32 23 44 24 C32 25 25 32 24 44 C23 32 16 25 4 24 C16 23 23 16 24 4 Z",
  check: "M6 26 C12 30 16 36 19 40 C24 28 32 16 44 6",
  squiggle: "M4 30 C10 16 16 16 20 28 S30 40 34 26 S42 14 46 22",
  bolt: "M28 4 L12 28 L24 28 L18 46 L38 20 L26 20 Z",
};
export function Doodle({ kind, className = "", color = "amber" }: { kind: keyof typeof DOODLES; className?: string; color?: "amber" | "mint" | "coral" | "sky" }) {
  const ref = useDraw<SVGSVGElement>();
  return <svg ref={ref} className={`doodle ink-${color} ${className}`} viewBox="0 0 48 48" aria-hidden="true"><path d={DOODLES[kind]} pathLength={1} /></svg>;
}
