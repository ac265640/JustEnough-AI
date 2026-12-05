import { useEffect, useState } from "react";

const GLYPHS = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789#%&*+=<>";

/** Text that scrambles and then resolves left to right (React Bits' DecryptedText idea). */
export function DecryptedText({ text, speed = 28, className = "" }: { text: string; speed?: number; className?: string }) {
  const [shown, setShown] = useState(text);
  const [done, setDone] = useState(0);
  useEffect(() => {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) { setShown(text); setDone(text.length); return; }
    let i = 0;
    setDone(0);
    const id = setInterval(() => {
      i += 1;
      const fixed = Math.floor(i / 2);
      setDone(fixed);
      setShown(text.split("").map((c, k) => (k < fixed || c === " " ? c : GLYPHS[(Math.random() * GLYPHS.length) | 0])).join(""));
      if (fixed >= text.length) clearInterval(id);
    }, speed);
    return () => clearInterval(id);
  }, [text, speed]);
  return (
    <span className={`decrypt ${className}`} aria-label={text}>
      <span aria-hidden="true">{shown.slice(0, done)}</span>
      <span aria-hidden="true" className="enc">{shown.slice(done)}</span>
    </span>
  );
}
