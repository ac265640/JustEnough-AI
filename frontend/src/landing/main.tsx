import React, { useLayoutEffect } from "react";
import ReactDOM from "react-dom/client";
import Lenis from "lenis";
import { gsap } from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import { Close, Guarantee, Hero, Nav, Proof, Stack, Statement } from "./Sections";
import { Triage } from "./Triage";
import { Flow } from "./Flow";
import "./landing.css";

gsap.registerPlugin(ScrollTrigger);

function useSmoothScroll() {
  useLayoutEffect(() => {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const lenis = new Lenis({ duration: 1.15, easing: (t) => 1 - Math.pow(1 - t, 4), smoothWheel: true });
    lenis.on("scroll", ScrollTrigger.update);
    const tick = (time: number) => lenis.raf(time * 1000);
    gsap.ticker.add(tick);
    gsap.ticker.lagSmoothing(0);
    const click = (e: MouseEvent) => {
      const a = (e.target as HTMLElement).closest<HTMLAnchorElement>('a[href^="#"]');
      if (!a || e.metaKey || e.ctrlKey) return;
      const id = a.getAttribute("href")!;
      const el = id === "#top" ? 0 : document.querySelector<HTMLElement>(id);
      if (el === null) return;
      e.preventDefault();
      lenis.scrollTo(el, { duration: 1.6 });
      history.replaceState(null, "", id);
    };
    document.addEventListener("click", click);
    return () => { gsap.ticker.remove(tick); lenis.destroy(); document.removeEventListener("click", click); };
  }, []);
}

function Landing() {
  useSmoothScroll();
  useLayoutEffect(() => {
    document.fonts?.ready.then(() => ScrollTrigger.refresh());
  }, []);
  return (
    <>
      <a className="skip" href="#problem">Skip to content</a>
      <Nav />
      <main>
        <Hero />
        <Triage />
        <Statement />
        <Flow />
        <Guarantee />
        <Proof />
        <Stack />
      </main>
      <Close />
      <div className="grain" aria-hidden="true" />
    </>
  );
}

ReactDOM.createRoot(document.getElementById("root")!).render(<React.StrictMode><Landing /></React.StrictMode>);
