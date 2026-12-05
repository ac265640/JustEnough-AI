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
