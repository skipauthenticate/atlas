import { type MutableRefObject, useEffect, useRef } from "react";
import type { Phase } from "../live/useLive";
import css from "./Orb.module.css";

const SIZE = 128;

/** The call's state at a glance: contour rings move with the phase; color says who is talking. */
export function Orb({ phase, level, onClick }: { phase: Phase; level: MutableRefObject<number>; onClick: () => void }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const phaseRef = useRef(phase);
  phaseRef.current = phase;

  useEffect(() => {
    const el = canvas.current!;
    const ctx = el.getContext("2d")!;
    const dpr = window.devicePixelRatio || 1;
    el.width = el.height = SIZE * dpr;
    ctx.scale(dpr, dpr);
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    let smooth = 0;
    let frame = 0;

    const draw = (t: number) => {
      const p = phaseRef.current;
      const styles = getComputedStyle(el);
      const ink = styles.getPropertyValue(p === "speaking" ? "--voice-9" : p === "off" ? "--gray-7" : "--accent-9").trim();
      smooth += ((p === "hearing" ? Math.min(level.current * 9, 1) : 0) - smooth) * 0.25;
      const s = still ? 0 : t / 1000;
      const c = SIZE / 2;
      ctx.clearRect(0, 0, SIZE, SIZE);
      ctx.strokeStyle = ink;
      ctx.lineJoin = "round";

      // Contour rings, like a summit on a survey map. The voice raises the terrain;
      // Atlas speaking sends rings outward; thinking turns them.
      const rings = 6;
      for (let k = 0; k < rings; k++) {
        const f = k / (rings - 1); // 0 inner .. 1 outer
        const travel = p === "speaking" ? (s * 0.9 + f) % 1 : f;
        const r0 = 14 + travel * 44;
        const breathe = p === "listening" || p === "waiting" ? 1.5 * Math.sin(s * 1.6 - f * 2) : 0;
        const spin = p === "thinking" || p === "starting" ? s * (0.6 + f) : 0;
        ctx.globalAlpha = p === "speaking" ? 0.9 * (1 - travel) + 0.1 : 0.95 - f * 0.6;
        ctx.lineWidth = k === 0 ? 2.2 : 1.3;
        if (p === "thinking" || p === "starting") ctx.setLineDash([3 + f * 10, 4 + f * 6]);
        else ctx.setLineDash([]);
        ctx.beginPath();
        for (let i = 0; i <= 72; i++) {
          const a = (i / 72) * Math.PI * 2 + spin;
          const terrain =
            (2 + 3 * f) * Math.sin(a * 2 + 0.7 * k) * 0.6 +
            smooth * (4 + 10 * f) * Math.sin(a * 3 + s * 5 + k) +
            breathe;
          const r = r0 + terrain;
          const x = c + r * Math.cos(a);
          const y = c + r * Math.sin(a) * 0.92;
          i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
        }
        ctx.stroke();
      }
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
      // The summit marker: solid while listening, three beats while waiting for more.
      ctx.fillStyle = ink;
      if (p === "waiting") {
        for (let i = 0; i < 3; i++) {
          ctx.globalAlpha = 0.35 + 0.65 * Math.max(0, Math.sin(s * 4 - i * 0.9));
          ctx.beginPath();
          ctx.arc(c - 8 + i * 8, c, 2.4, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.globalAlpha = 1;
      } else {
        ctx.beginPath();
        ctx.arc(c, c, 3 + 3 * smooth, 0, Math.PI * 2);
        ctx.fill();
      }
      frame = requestAnimationFrame(draw);
    };
    frame = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(frame);
  }, [level]);

  return (
    // A large pointer target only; the labelled call button next to it serves keyboards and screen readers.
    <button className={css.orb} onClick={onClick} tabIndex={-1} aria-hidden="true">
      <canvas ref={canvas} style={{ width: SIZE, height: SIZE }} aria-hidden="true" />
    </button>
  );
}
