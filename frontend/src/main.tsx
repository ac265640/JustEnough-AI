import { StrictMode, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import Lenis from "lenis";
import { gsap } from "gsap";
import "./styles.css";
import { API_BASE, getJSON } from "./api";
import { Reveal } from "./bits/Reveal";
import { useSpotlight } from "./bits/Spotlight";
import { Arena } from "./views/Arena";
import { CommandCenter } from "./views/CommandCenter";
import { Ops } from "./views/Ops";

const VIEWS = {
  command: { label: "Command Center", key: "1", title: "Ask, and watch it pick *just enough*", lead: "Pick a scenario and run it. The map shows the route the planner chose, the steps explain each decision in plain words, and the gate tells you how far to trust the answer." },
  arena: { label: "Benchmark Arena", key: "2", title: "The proof, *measured*", lead: "Every number here comes from a stored run. Hover the routes, drag the error target, and see what the guarantee actually delivered on data it never saw." },
  ops: { label: "Ops and learning", key: "3", title: "It keeps *learning*", lead: "Provider health, what the learner believes about each route, and how it recovers when the traffic changes under it." },
} as const;
type View = keyof typeof VIEWS;

const ICON: Record<View, JSX.Element> = {
  command: <svg viewBox="0 0 24 24"><path d="M4 17l6-6-6-6" /><path d="M12 19h8" /></svg>,
  arena: <svg viewBox="0 0 24 24"><path d="M4 20V10M10 20V4M16 20v-7M22 20H2" /></svg>,
  ops: <svg viewBox="0 0 24 24"><path d="M3 12h4l3-8 4 16 3-8h4" /></svg>,
};
const PROVIDER_ICON: Record<string, string> = { gemini: "gemini", groq: "groq", cohere: "cohere", ollama: "ollama" };

type Circuit = { provider: string; state: string; recent_failures: number; recent_calls: number };

function Health() {
  const [circuits, setCircuits] = useState<Circuit[] | null>(null);
  const [hosted, setHosted] = useState(false);
  useEffect(() => {
    const load = () => getJSON<{ circuits: Record<string, Circuit>; hosted?: boolean }>("/v1/status").then((s) => {
      setCircuits(s ? Object.values(s.circuits) : null);
      if (s) setHosted(!!s.hosted);
    });
    load();
    const t = setInterval(load, 6000);
    return () => clearInterval(t);
  }, []);
  return (
    <div className="health" aria-live="polite">
      <div className="health__title"><span>Providers</span><span>{circuits ? "live" : "offline"}</span></div>
      {circuits ? circuits.map((c) => (
        <div className="health__row" key={c.provider}>
          <i className={`dot ${c.state === "closed" ? "ok" : c.state === "open" ? "bad" : "warn"}`} />
          {PROVIDER_ICON[c.provider] && <img src={`/assets/icons/${PROVIDER_ICON[c.provider]}.svg`} alt="" />}
          {c.provider}
          <span>{c.recent_failures}/{c.recent_calls}</span>
        </div>
      )) : API_BASE
        ? <div className="small muted">Waking the free server. The first request after a quiet spell takes about a minute.</div>
        : <div className="small muted">Start the gateway: <code>make gateway</code></div>}
      {hosted && <p className="small muted health__note">Hosted demo: the laptop's local models are replaced by Qwen3.8 27B on Groq, and private mode is off. The benchmark ran the laptop build.</p>}
    </div>
  );
}

function App() {
  const initial = location.hash.slice(1) as View;
  const [view, setView] = useState<View>(initial in VIEWS ? initial : "command");
  const pip = useRef<HTMLSpanElement>(null);
  const nav = useRef<HTMLElement>(null);
  useSpotlight();

  const go = (v: View) => { setView(v); history.replaceState(null, "", `#${v}`); window.scrollTo({ top: 0 }); };

  useEffect(() => {
    const onHash = () => { const v = location.hash.slice(1) as View; if (v in VIEWS) setView(v); };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest("input, textarea, select")) return;
      const hit = (Object.keys(VIEWS) as View[]).find((v) => VIEWS[v].key === e.key);
      if (hit) go(hit);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // the rail's marker glides to the page you are on
  useEffect(() => {
    const on = nav.current?.querySelector<HTMLElement>(".rail__item.is-on");
    if (on && pip.current) gsap.to(pip.current, { top: on.offsetTop + 8, height: on.offsetHeight - 16, duration: 0.45, ease: "power3.out" });
  }, [view]);

  // smooth wheel scrolling for the page column
  useEffect(() => {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const lenis = new Lenis({ duration: 1.0, smoothWheel: true });
    const tick = (t: number) => lenis.raf(t * 1000);
    gsap.ticker.add(tick);
    return () => { gsap.ticker.remove(tick); lenis.destroy(); };
  }, []);

  const meta = VIEWS[view];
  return (
    <div className="shell">
      <aside className="rail" aria-label="Console">
        <a className="rail__logo" href="/">
          <svg viewBox="0 0 32 32" aria-hidden="true"><rect width="32" height="32" rx="4" fill="#0f5257" /><rect x="8" y="9" width="16" height="3.4" rx="1" fill="#c3d7e5" /><rect x="8" y="14.3" width="12" height="3.4" rx="1" fill="#c3d7e5" opacity=".75" /><rect x="8" y="19.6" width="8" height="3.4" rx="1" fill="#c3d7e5" opacity=".5" /></svg>
          JustEnough
        </a>
        <span className="rail__label">Console</span>
        <nav ref={nav} className="rail__nav">
          <span className="rail__pip" ref={pip} />
          {(Object.keys(VIEWS) as View[]).map((v) => (
            <button key={v} className={`rail__item ${view === v ? "is-on" : ""}`} aria-current={view === v ? "page" : undefined} onClick={() => go(v)}>
              {ICON[v]}{VIEWS[v].label}<kbd>{VIEWS[v].key}</kbd>
            </button>
          ))}
        </nav>
        <span className="rail__label">Reference</span>
        <a className="rail__item" href="https://github.com/ac265640/JustEnough-AI"><svg viewBox="0 0 24 24"><path d="M9 19c-5 1.5-5-2.5-7-3m14 6v-3.9a3.4 3.4 0 0 0-1-2.6c3.1-.3 6.4-1.5 6.4-7A5.4 5.4 0 0 0 20 4.8 5 5 0 0 0 19.9 1S18.7.7 16 2.5a13.4 13.4 0 0 0-7 0C6.3.7 5.1 1 5.1 1A5 5 0 0 0 5 4.8a5.4 5.4 0 0 0-1.5 3.7c0 5.4 3.3 6.6 6.4 7a3.4 3.4 0 0 0-1 2.6V22" /></svg>Source code</a>
        <a className="rail__item" href="https://github.com/ac265640/JustEnough-AI/blob/main/docs/disclosure.md"><svg viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" /><path d="M14 2v6h6M8 13h8M8 17h5" /></svg>Model disclosure</a>
        <div className="rail__foot">
          <Health />
          <a className="rail__back" href="/">← Back to the overview</a>
        </div>
      </aside>
      <div className="main">
        <header className="topbar">
          <span className="topbar__crumb">Console / <b>{meta.label}</b></span>
          <span className="topbar__sp" />
          <span className="pill">OpenAI-compatible · /v1/chat/completions</span>
        </header>
        <main className="page">
          <Reveal k={view} y={10}>
            <div className="page__head">
              <div><h1>{meta.title.split("*").map((t, i) => (i % 2 ? <em key={i}>{t}</em> : t))}</h1><p>{meta.lead}</p></div>
            </div>
          </Reveal>
          {view === "command" && <CommandCenter />}
          {view === "arena" && <Arena />}
          {view === "ops" && <Ops />}
        </main>
      </div>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);
