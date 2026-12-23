"use client";
import { useState, useEffect, useRef } from "react";
import Sculpture from "./sculpture";

const studies = [
  {
    name: "Unified memory",
    label: "A continuous knot of fine rings",
    note: "The CPU and GPU share the same arrays. Both can work on the data without copying it between devices.",
  },
  {
    name: "Lazy evaluation",
    label: "A folded wave of rings",
    note: "Operations build up like a wave. MLX waits until you need a result before computing it.",
  },
  {
    name: "Dynamic graphs",
    label: "A loop with five changing lobes",
    note: "As your Python code takes different paths, MLX builds a computation graph that follows each turn.",
  },
];
const step = (n: number) => (n + studies.length) % studies.length;
export default function Gallery({ children }: { children: React.ReactNode }) {
  const [study, select] = useState(0);
  const [playing, play] = useState(false);
  const save = useRef<(() => void) | null>(null);
  useEffect(() => {
    const media = matchMedia("(prefers-reduced-motion: reduce)");
    const sync = () => play(!media.matches);
    sync();
    const navigate = (e: KeyboardEvent) => {
      if (
        e.altKey ||
        e.metaKey ||
        e.ctrlKey ||
        document.querySelector("dialog[open]")
      )
        return;
      if (e.key === "ArrowLeft" || e.key === "ArrowRight")
        select((n) => step(n + (e.key === "ArrowLeft" ? -1 : 1)));
    };
    media.addEventListener("change", sync);
    window.addEventListener("keydown", navigate);
    return () => {
      media.removeEventListener("change", sync);
      window.removeEventListener("keydown", navigate);
    };
  }, []);
  return (
    <>
      <main>
        <article>
          {children}
          <div className="list" role="group" aria-label="Visual studies">
            {studies.map(({ name, note }, i) => (
              <section key={name}>
                <button aria-pressed={study === i} onClick={() => select(i)}>
                  <small>0{i + 1}</small>
                  {name}
                </button>
                {study === i && <p>{note}</p>}
              </section>
            ))}
          </div>
        </article>
        <Sculpture
          key={study}
          study={study}
          playing={playing}
          label={studies[study].label}
          save={save}
        />
      </main>
      <footer>
        <div className="actions">
          <button id="motion" onClick={() => play(!playing)}>
            <svg viewBox="0 0 14 14">
              <path
                d={playing ? "M2 1h3v12H2zm7 0h3v12H9z" : "M2 1l11 6-11 6z"}
              />
            </svg>
            {playing ? "Pause motion" : "Play motion"}
          </button>
          <button
            className="save"
            aria-label="Save PNG"
            title="Save PNG (2400 × 2400)"
            onClick={() => save.current?.()}
          >
            <svg
              width="18"
              height="18"
              viewBox="0 0 20 20"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.5"
            >
              <path d="M10 2v11M5 8l5 5 5-5M2 13v4h16v-4" />
            </svg>
            <span>Save PNG</span>
          </button>
        </div>
        <div className="controls">
          <output aria-live="polite">
            Fig. 0{study + 1} / 03
            <span className="sr"> {studies[study].name}</span>
          </output>
          {[-1, 1].map((delta) => (
            <button
              key={delta}
              className="round"
              aria-label={delta === 1 ? "Next study" : "Previous study"}
              onClick={() => select(step(study + delta))}
            >
              <svg width="22" height="22" viewBox="0 0 24 24">
                <path
                  d={
                    delta === 1
                      ? "M3 12h18m-7-7 7 7-7 7"
                      : "M21 12H3m7-7-7 7 7 7"
                  }
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.5"
                />
              </svg>
            </button>
          ))}
        </div>
      </footer>
    </>
  );
}
