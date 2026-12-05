import { StrictMode, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";
import { Arena } from "./views/Arena";
import { CommandCenter } from "./views/CommandCenter";
import { Ops } from "./views/Ops";

const VIEWS = { command: "Command Center", arena: "Benchmark Arena", ops: "Self-Optimization & Ops" } as const;
type View = keyof typeof VIEWS;

function App() {
  const [view, setView] = useState<View>((location.hash.slice(1) as View) in VIEWS ? (location.hash.slice(1) as View) : "command");
  const go = (v: View) => { setView(v); location.hash = v; };
  return (
    <>
      <header className="top">
        <div className="brand">Just<span>Enough</span> AI</div>
        <nav className="tabs">
          {(Object.keys(VIEWS) as View[]).map((v) => (
            <button key={v} className={`tab ${view === v ? "on" : ""}`} onClick={() => go(v)}>{VIEWS[v]}</button>
          ))}
        </nav>
        <div className="meta">Mission Control</div>
      </header>
      <main className="page">
        {view === "command" && <CommandCenter />}
        {view === "arena" && <Arena />}
        {view === "ops" && <Ops />}
      </main>
    </>
  );
}

createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);
