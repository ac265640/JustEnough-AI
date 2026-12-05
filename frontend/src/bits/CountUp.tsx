import { useEffect, useRef } from "react";
import { gsap } from "gsap";

/** A number that counts from its last value to the new one (React Bits' CountUp idea, driven by GSAP). */
export function CountUp({ value, format, duration = 0.9 }: { value: number; format: (v: number) => string; duration?: number }) {
  const ref = useRef<HTMLSpanElement>(null);
  const last = useRef(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const o = { v: last.current };
    const tw = gsap.to(o, { v: value, duration, ease: "power3.out", onUpdate: () => { el.textContent = format(o.v); } });
    last.current = value;
    return () => { tw.kill(); };
  }, [value, format, duration]);
  return <span ref={ref}>{format(last.current)}</span>;
}
