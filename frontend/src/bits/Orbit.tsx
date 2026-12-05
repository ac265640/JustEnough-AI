import { useEffect, useRef } from "react";

/** A quiet canvas of drifting route nodes joined by faint lines, for the empty state (a light take on React Bits' backgrounds). */
export function Orbit() {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current!;
    const ctx = c.getContext("2d")!;
    const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
    let raf = 0;
    const dpr = Math.min(2, devicePixelRatio || 1);
    const pts = Array.from({ length: 46 }, () => ({ x: Math.random(), y: Math.random(), vx: (Math.random() - 0.5) * 0.00035, vy: (Math.random() - 0.5) * 0.00035 }));
    const size = () => { c.width = c.clientWidth * dpr; c.height = c.clientHeight * dpr; };
    size();
    const ro = new ResizeObserver(size);
    ro.observe(c);
    const draw = () => {
      const w = c.width, h = c.height;
      ctx.clearRect(0, 0, w, h);
      for (const p of pts) { p.x = (p.x + p.vx + 1) % 1; p.y = (p.y + p.vy + 1) % 1; }
      for (let i = 0; i < pts.length; i++) for (let j = i + 1; j < pts.length; j++) {
        const dx = (pts[i].x - pts[j].x) * w, dy = (pts[i].y - pts[j].y) * h, d = Math.hypot(dx, dy);
        if (d < 150 * dpr) { ctx.strokeStyle = `rgba(143,208,196,${0.16 * (1 - d / (150 * dpr))})`; ctx.lineWidth = dpr; ctx.beginPath(); ctx.moveTo(pts[i].x * w, pts[i].y * h); ctx.lineTo(pts[j].x * w, pts[j].y * h); ctx.stroke(); }
      }
      for (const p of pts) { ctx.fillStyle = "rgba(195,215,229,0.5)"; ctx.beginPath(); ctx.arc(p.x * w, p.y * h, 1.6 * dpr, 0, 7); ctx.fill(); }
      if (!reduced) raf = requestAnimationFrame(draw);
    };
    draw();
    return () => { cancelAnimationFrame(raf); ro.disconnect(); };
  }, []);
  return <canvas ref={ref} className="orbit" aria-hidden="true" style={{ width: "100%", height: "100%" }} />;
}
