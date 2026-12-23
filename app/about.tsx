"use client";
import { useRef } from "react";
export default function About() {
  const dialog = useRef<HTMLDialogElement>(null);
  return (
    <>
      <button onClick={() => dialog.current?.showModal()}>About</button>
      <dialog ref={dialog} aria-labelledby="heading">
        <button
          className="round"
          aria-label="Close"
          onClick={() => dialog.current?.close()}
        >
          ✕
        </button>
        <h2 id="heading">A visual tribute</h2>
        <p>
          Three studies in motion celebrate MLX, an open-source array framework
          from Apple’s machine learning researchers.
        </p>
        <p>
          Each sculpture is a visual interpretation. Drag it to rotate, use the
          arrow keys to switch studies, or save a print of the current view.
        </p>
        <small>Independent project · Unaffiliated with Apple</small>
      </dialog>
    </>
  );
}
