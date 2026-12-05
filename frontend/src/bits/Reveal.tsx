import { useGSAP } from "@gsap/react";
import { gsap } from "gsap";
import { useRef, type ReactNode } from "react";

gsap.registerPlugin(useGSAP);

/** Children rise into place once, staggered, whenever `k` changes (a page switch, a new answer). */
export function Reveal({ children, k, className = "", y = 14, stagger = 0.06 }: { children: ReactNode; k: string | number; className?: string; y?: number; stagger?: number }) {
  const ref = useRef<HTMLDivElement>(null);
  useGSAP(() => {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    gsap.from(ref.current!.children, { y, opacity: 0, duration: 0.6, ease: "power3.out", stagger, clearProps: "transform,opacity" });
  }, { scope: ref, dependencies: [k] });
  return <div ref={ref} className={`reveal ${className}`}>{children}</div>;
}
