import { useLayoutEffect, useRef, useState } from "react";

/** A segmented control whose thumb slides to the chosen option. */
export function Segmented({ options, value, onChange, label }: { options: string[]; value: string; onChange: (v: string) => void; label: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const [thumb, setThumb] = useState({ left: 3, width: 0 });
  useLayoutEffect(() => {
    const b = ref.current?.querySelector<HTMLButtonElement>(`button[data-v="${value}"]`);
    if (b) setThumb({ left: b.offsetLeft, width: b.offsetWidth });
  }, [value]);
  return (
    <div className="seg" ref={ref} role="radiogroup" aria-label={label}>
      <span className="seg__thumb" style={{ left: thumb.left, width: thumb.width }} />
      {options.map((o) => (
        <button key={o} data-v={o} role="radio" aria-checked={o === value} className={o === value ? "is-on" : ""} onClick={() => onChange(o)}>{o}</button>
      ))}
    </div>
  );
}
