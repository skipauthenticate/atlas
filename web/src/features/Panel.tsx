import { Timer as TimerIcon } from "lucide-react";
import { useEffect, useState } from "react";
import type { Timer } from "../live/protocol";
import type { Turn } from "../live/useLive";
import css from "./Panel.module.css";

type Props = { tab: "now" | "latency"; onTab: (t: "now" | "latency") => void; timers: Timer[]; lists: Record<string, string[]>; turns: Turn[] };

export function Panel({ tab, onTab, timers, lists, turns }: Props) {
  return (
    <aside className={css.panel} aria-label="Details">
      <div className={css.tabs} role="tablist">
        <button role="tab" aria-selected={tab === "now"} onClick={() => onTab("now")}>
          Now
        </button>
        <button role="tab" aria-selected={tab === "latency"} onClick={() => onTab("latency")}>
          Latency
        </button>
      </div>
      {tab === "now" ? <Now timers={timers} lists={lists} /> : <Latency turns={turns} />}
    </aside>
  );
}

function Now({ timers, lists }: { timers: Timer[]; lists: Record<string, string[]> }) {
  const [, tick] = useState(0);
  useEffect(() => {
    if (!timers.length) return;
    const t = setInterval(() => tick((n) => n + 1), 1000);
    return () => clearInterval(t);
  }, [timers.length]);
  const names = Object.keys(lists);
  return (
    <div className={css.body}>
      <h2 className="legend">Timers</h2>
      {timers.length ? (
        <ul className={css.cards}>
          {timers.map((t) => (
            <li key={t.id} className={css.timer}>
              <TimerIcon size={16} />
              <span>{t.label || "Timer"}</span>
              <time>{clock(t.ends - Date.now() / 1000)}</time>
            </li>
          ))}
        </ul>
      ) : (
        <p className={css.hint}>“Set a timer for five minutes.”</p>
      )}
      <h2 className="legend">Lists</h2>
      {names.length ? (
        names.map((n) => (
          <section key={n} className={css.listCard}>
            <h3>{n}</h3>
            <ul>
              {lists[n].map((item, i) => (
                <li key={i}>{item}</li>
              ))}
            </ul>
          </section>
        ))
      ) : (
        <p className={css.hint}>“Add eggs to my shopping list.” Lists are kept between conversations.</p>
      )}
    </div>
  );
}

const STAGES = [
  ["transcribed", "Words recognized"],
  ["first_token", "Model's first word"],
  ["first_audio", "First audio sent"],
] as const;

function Latency({ turns }: { turns: Turn[] }) {
  const measured = turns.filter((t) => t.endToSound !== undefined);
  const sorted = measured.map((t) => t.endToSound!).sort((a, b) => a - b);
  const median = sorted.length ? sorted[Math.floor(sorted.length / 2)] : null;
  const scale = Math.max(1200, ...measured.map((t) => t.endToSound!));
  return (
    <div className={css.body}>
      <div className={css.stat}>
        <span className="legend">Median · end of speech → first sound</span>
        <strong>{median === null ? "—" : `${median} ms`}</strong>
        <small>{measured.length} turns · includes the 250 ms pause that ends speech</small>
      </div>
      <ol className={css.turns}>
        {measured
          .slice()
          .reverse()
          .map((t) => (
            <li key={t.id}>
              <div className={css.turnHead}>
                <span>Reply {t.id}</span>
                <strong>{t.endToSound} ms</strong>
              </div>
              <div className={css.bar} style={{ width: `${(100 * t.endToSound!) / scale}%` }}>
                {STAGES.map(([k]) =>
                  t.marks[k] !== undefined && t.marks[k]! >= 0 && t.marks[k]! + 250 <= t.endToSound! ? (
                    <span key={k} className={css[k]} style={{ left: `${(100 * (t.marks[k]! + 250)) / t.endToSound!}%` }} />
                  ) : null,
                )}
              </div>
              <dl className={css.marks}>
                {STAGES.map(([k, label]) =>
                  t.marks[k] !== undefined ? (
                    <div key={k}>
                      <dt>{label}</dt>
                      <dd>{t.marks[k]! < 0 ? `${-t.marks[k]!} ms early` : `${t.marks[k]} ms`}</dd>
                    </div>
                  ) : null,
                )}
              </dl>
            </li>
          ))}
      </ol>
      {measured.length === 0 ? <p className={css.hint}>Talk to Atlas to see how long each reply takes, stage by stage.</p> : null}
    </div>
  );
}

function clock(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const pad = (n: number) => String(n).padStart(2, "0");
  return h ? `${h}:${pad(m)}:${pad(s % 60)}` : `${m}:${pad(s % 60)}`;
}
