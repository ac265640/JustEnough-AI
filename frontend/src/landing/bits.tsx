import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { gsap } from "gsap";
import { SplitText } from "gsap/SplitText";
import { ScrollTrigger } from "gsap/ScrollTrigger";

gsap.registerPlugin(SplitText, ScrollTrigger);
export const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

/** React Bits' Magnet: the child drifts toward the pointer while it is near. */
export function Magnet({ children, strength = 0.28, pad = 60 }: { children: ReactNode; strength?: number; pad?: number }) {
  const ref = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const el = ref.current!;
    if (reduced() || matchMedia("(pointer: coarse)").matches) return;
    const xTo = gsap.quickTo(el, "x", { duration: 0.6, ease: "elastic.out(1, 0.4)" });
    const yTo = gsap.quickTo(el, "y", { duration: 0.6, ease: "elastic.out(1, 0.4)" });
    const move = (e: PointerEvent) => {
      const r = el.getBoundingClientRect();
      const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
      const near = Math.abs(e.clientX - cx) < r.width / 2 + pad && Math.abs(e.clientY - cy) < r.height / 2 + pad;
      xTo(near ? (e.clientX - cx) * strength : 0); yTo(near ? (e.clientY - cy) * strength : 0);
    };
    addEventListener("pointermove", move);
    return () => removeEventListener("pointermove", move);
  }, [strength, pad]);
  return <span ref={ref} className="magnet">{children}</span>;
}

/** React Bits' SplitText: characters rise into place, once, when the line enters. */
export function Split({ children, as: Tag = "h2", className = "", delay = 0, stagger = 0.018, onScroll = true }: { children: ReactNode; as?: any; className?: string; delay?: number; stagger?: number; onScroll?: boolean }) {
  const ref = useRef<HTMLElement>(null);
  useLayoutEffect(() => {
    if (reduced()) return;
    const el = ref.current!;
    let split: SplitText | null = null;
    const ctx = gsap.context(() => {
      split = SplitText.create(el, { type: "words,chars", mask: "words", wordsClass: "sw" });
      gsap.from(split.chars, {
        yPercent: 110, opacity: 0, rotate: 6, duration: 0.9, ease: "expo.out", stagger, delay,
        ...(onScroll ? { scrollTrigger: { trigger: el, start: "top 85%", once: true } } : {}),
      });
    }, el);
    return () => { ctx.revert(); split?.revert(); };
  }, [delay, stagger, onScroll]);
  return <Tag ref={ref} className={className}>{children}</Tag>;
}

/** React Bits' RotatingText: one word at a time, each letter flipping in. */
export function Rotating({ words, every = 2200, className = "" }: { words: string[]; every?: number; className?: string }) {
  const [i, setI] = useState(0);
  const ref = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    if (reduced()) return;
    const id = setInterval(() => setI((v) => (v + 1) % words.length), every);
    return () => clearInterval(id);
  }, [words.length, every]);
  useLayoutEffect(() => {
    if (reduced() || !ref.current) return;
    const chars = ref.current.querySelectorAll(".rc");
    gsap.fromTo(chars, { yPercent: 100, opacity: 0 }, { yPercent: 0, opacity: 1, duration: 0.55, ease: "back.out(1.6)", stagger: 0.022 });
  }, [i]);
  const w = words[i];
  return (
    <span className={`rotating ${className}`} aria-live="polite">
      <span ref={ref} key={i} className="rotating__in">
        {w.split("").map((c, k) => <span key={k} className="rc">{c === " " ? " " : c}</span>)}
      </span>
    </span>
  );
}

/** A number that counts up the first time it scrolls into view. */
export function Count({ to, format, className = "", duration = 1.6 }: { to: number; format: (v: number) => string; className?: string; duration?: number }) {
  const ref = useRef<HTMLSpanElement>(null);
  useLayoutEffect(() => {
    const el = ref.current!;
    if (reduced()) { el.textContent = format(to); return; }
    const o = { v: 0 };
    el.textContent = format(0);
    const tw = gsap.to(o, { v: to, duration, ease: "power3.out", onUpdate: () => { el.textContent = format(o.v); }, scrollTrigger: { trigger: el, start: "top 92%", once: true } });
    return () => { tw.scrollTrigger?.kill(); tw.kill(); };
  }, [to]);
  return <span ref={ref} className={`num ${className}`}>{format(to)}</span>;
}

/** React Bits' ScrollReveal: words brighten as the paragraph is read. */
export function ReadAlong({ text, className = "", mark }: { text: string; className?: string; mark?: (w: string, i: number) => string | undefined }) {
  const ref = useRef<HTMLParagraphElement>(null);
  useLayoutEffect(() => {
    if (reduced()) return;
    const el = ref.current!;
    const ctx = gsap.context(() => {
      ScrollTrigger.create({ trigger: el, start: "top 45%", once: true, onEnter: () => el.querySelectorAll(".hi").forEach((h, i) => setTimeout(() => h.classList.add("is-drawn"), i * 350)) });
      gsap.fromTo(el.querySelectorAll(".ra"), { opacity: 0.16 }, { opacity: 1, stagger: 0.05, ease: "none", scrollTrigger: { trigger: el, start: "top 80%", end: "bottom 45%", scrub: true } });
    }, el);
    return () => ctx.revert();
  }, [text]);
  return <p ref={ref} className={className}>{text.split(" ").map((w, i) => <span key={i} className="ra"><span className={mark?.(w, i)}>{w}</span> </span>)}</p>;
}

/** Spotlight follow on a card (React Bits' SpotlightCard). */
export function onSpot(e: React.PointerEvent<HTMLElement>) {
  const r = e.currentTarget.getBoundingClientRect();
  e.currentTarget.style.setProperty("--mx", `${e.clientX - r.left}px`);
  e.currentTarget.style.setProperty("--my", `${e.clientY - r.top}px`);
}
