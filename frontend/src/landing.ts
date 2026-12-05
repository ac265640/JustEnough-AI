// Landing page motion: Lenis smooth scrolling driven by the GSAP ticker, and in-page anchors that glide.
// Everything else on the page (hero entrance, hover layer, card loops, the two moments, the hero effect)
// comes from the design kit under /assets. Reduced motion: native scrolling, nothing added.
import Lenis from "lenis";
import { gsap } from "gsap";

const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;

if (!reduced) {
  const lenis = new Lenis({ duration: 1.1, easing: (t) => 1 - Math.pow(1 - t, 3), smoothWheel: true });
  gsap.ticker.add((time) => lenis.raf(time * 1000));
  gsap.ticker.lagSmoothing(0);
  document.addEventListener("click", (e) => {
    const a = (e.target as HTMLElement).closest<HTMLAnchorElement>('a[href^="#"]');
    if (!a || e.defaultPrevented || e.metaKey || e.ctrlKey) return;
    const id = a.getAttribute("href")!;
    const el = id === "#top" ? document.body : document.querySelector(id);
    if (!el) return;
    e.preventDefault();
    lenis.scrollTo(el as HTMLElement, { offset: 0 });
    history.pushState(null, "", id);
  });
  (window as unknown as { __lenis: Lenis }).__lenis = lenis;
}
