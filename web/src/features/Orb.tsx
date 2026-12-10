import { type MutableRefObject, useEffect, useRef } from "react";
import type { Phase } from "../live/useLive";
import css from "./Orb.module.css";

/**
 * The original Atlas sphere: latitude rings on a slowly turning surface. Your voice and
 * Atlas's voice ripple the same surface; it rests, still, when no call is on.
 */
export function Orb({ phase, level }: { phase: Phase | "muted"; level: MutableRefObject<number> }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const phaseRef = useRef(phase);
  phaseRef.current = phase;

  useEffect(() => {
    const el = canvas.current!;
    const ctx = el.getContext("2d")!;
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const size = () => {
      const ratio = Math.min(devicePixelRatio || 1, 2);
      const r = el.getBoundingClientRect();
      el.width = Math.max(1, Math.round(r.width * ratio));
      el.height = Math.max(1, Math.round(r.height * ratio));
    };
    const observer = new ResizeObserver(size);
    observer.observe(el);
    size();
    let smooth = 0;
    let frame = 0;
    const start = performance.now();

    const draw = (now: number) => {
      const p = phaseRef.current;
      const t = still ? 0 : (now - start) / 1000;
      const active = p !== "off" && p !== "muted";
      const target =
        p === "hearing" ? Math.min(level.current * 9, 1) : p === "speaking" ? 0.3 + 0.18 * Math.sin(t * 7) * Math.sin(t * 2.3) : p === "thinking" || p === "starting" ? 0.1 : p === "waiting" ? 0.06 + 0.04 * Math.sin(t * 4) : 0;
      smooth += (target - smooth) * (target > smooth ? 0.3 : 0.08);
      const energy = active ? Math.max(smooth, 0.035) : 0.018;
      const { width, height } = el;
      const scale = Math.min(width, height);
      const radius = scale * (0.4 + energy * 0.035);
      const turn = active ? t * (p === "thinking" || p === "starting" ? 0.9 : 0.34) : 0;
      ctx.clearRect(0, 0, width, height);
      ctx.save();
      ctx.translate(width / 2, height / 2);
      ctx.rotate(-0.31);
      ctx.lineWidth = Math.max(1, scale * 0.0032);
      ctx.globalAlpha = active ? 1 : 0.55;
      const rings = 32;
      for (let row = 0; row < rings; row++) {
        const lat = -Math.PI / 2 + (Math.PI * (row + 0.5)) / rings;
        const y = Math.sin(lat);
        const belt = Math.cos(lat);
        ctx.beginPath();
        for (let i = 0; i <= 112; i++) {
          const a = (Math.PI * 2 * i) / 112;
          const ripple = Math.sin(3 * a + 4 * lat + turn) + Math.cos(2 * a - 5 * lat - turn);
          const contour = 1 + (0.07 + 0.13 * energy) * ripple * belt;
          const x = belt * Math.cos(a) * contour;
          const z = belt * Math.sin(a) * contour;
          const py = 0.92 * y + 0.38 * z + 0.08 * ripple * belt;
          i ? ctx.lineTo(x * radius, py * radius) : ctx.moveTo(x * radius, py * radius);
        }
        ctx.closePath();
        ctx.strokeStyle = `rgba(255, ${Math.round(125 + 71 * (1 - row / rings))}, 98, 0.88)`;
        ctx.stroke();
      }
      ctx.restore();
      frame = requestAnimationFrame(draw);
    };
    frame = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
    };
  }, [level]);

  return <canvas ref={canvas} className={css.orb} aria-hidden="true" />;
}
