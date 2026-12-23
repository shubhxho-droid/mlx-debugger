import { useEffect, useRef, type RefObject } from "react";
import { draw } from "./geometry";

type Props = {
  study: number;
  label: string;
  playing: boolean;
  save: RefObject<(() => void) | null>;
};

export default function Sculpture({ study, label, playing, save }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const pose = useRef({ phase: 0, rotation: 0 });
  useEffect(() => {
    const surface = canvas.current!;
    const ctx = surface.getContext("2d")!;
    const view = pose.current;
    let drag: number | null = null;
    function paint() {
      if (surface.clientWidth)
        draw(ctx, study, view.phase, view.rotation, surface.clientWidth);
    }
    const observer = new ResizeObserver(() => {
      const ratio = Math.min(3, devicePixelRatio);
      surface.width = surface.clientWidth * ratio;
      surface.height = surface.clientHeight * ratio;
      paint();
    });
    observer.observe(surface);
    surface.onpointerdown = (e) => {
      if (!e.isPrimary) return;
      drag = e.clientX;
      surface.setPointerCapture(e.pointerId);
    };
    surface.onpointermove = (e) => {
      if (drag === null || !e.isPrimary) return;
      view.rotation += ((e.clientX - drag) * 5) / surface.clientWidth;
      drag = e.clientX;
      paint();
    };
    surface.onlostpointercapture = () => (drag = null);
    save.current = () => {
      const print = document.createElement("canvas");
      print.width = print.height = 2400;
      draw(print.getContext("2d")!, study, view.phase, view.rotation, 820);
      print.toBlob((blob) => {
        if (!blob) return;
        const link = document.createElement("a");
        link.href = URL.createObjectURL(blob);
        link.download = "mlx-study-0" + (study + 1) + ".png";
        link.click();
        setTimeout(() => URL.revokeObjectURL(link.href), 30000);
      });
    };
    let id = 0,
      last = 0;
    function frame(now: number) {
      if (now - last >= 32) {
        if (drag === null) {
          view.phase += Math.min(now - last, 60) * 0.00032;
          paint();
        }
        last = now;
      }
      id = requestAnimationFrame(frame);
    }
    if (playing) id = requestAnimationFrame(frame);
    return () => {
      cancelAnimationFrame(id);
      observer.disconnect();
      surface.onpointerdown =
        surface.onpointermove =
        surface.onlostpointercapture =
          null;
      save.current = null;
    };
  }, [study, playing, save]);
  return (
    <figure>
      <canvas ref={canvas} role="img" aria-label={label} />
      {[1, 2, 3, 4].map((n) => (
        <i key={n} aria-hidden="true">
          +
        </i>
      ))}
    </figure>
  );
}
