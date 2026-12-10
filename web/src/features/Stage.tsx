import { Check, ListChecks, LoaderCircle, Mic, MicOff, Phone, PhoneOff, Square, Timer as TimerIcon, Wrench } from "lucide-react";
import { type MutableRefObject, useEffect, useRef, useState } from "react";
import type { Timer } from "../live/protocol";
import type { AssistantItem, Item, Phase, ToolUse, Turn } from "../live/useLive";
import { Button } from "../ui";
import { Orb } from "./Orb";
import css from "./Stage.module.css";

type Shown = Phase | "muted";

const STATE: Record<Shown, [word: string, hint: string]> = {
  off: ["Standby", "Atlas opens your microphone when you start the call."],
  starting: ["Starting", "Allow the microphone if the browser asks."],
  listening: ["Listening", "Speak whenever you like."],
  hearing: ["Hearing you", "Pause when you're done."],
  waiting: ["Go on…", "That sounded unfinished, so Atlas is waiting."],
  thinking: ["Thinking", "Talk to change your request."],
  speaking: ["Speaking", "Talk over Atlas to cut in, or say “stop”."],
  muted: ["Muted", "Hold Space to talk, or unmute."],
};

const TOOL_NAMES: Record<string, string> = {
  get_time: "Clock",
  get_weather: "Weather",
  calculate: "Calculator",
  convert_units: "Units",
  timer: "Timer",
  list_items: "List",
  web_search: "Web search",
};

type Props = {
  phase: Phase;
  level: MutableRefObject<number>;
  callOn: boolean;
  muted: boolean;
  model: string | null;
  items: Item[];
  turns: Turn[];
  timers: Timer[];
  lists: Record<string, string[]>;
  onCall: () => void;
  onMute: () => void;
  onInterrupt: () => void;
};

export function Stage({ phase, level, callOn, muted, model, items, turns, timers, lists, onCall, onMute, onInterrupt }: Props) {
  const shown: Shown = callOn && muted ? "muted" : phase;
  const [word, hint] = STATE[shown];
  return (
    <section className={css.stage} data-state={shown} aria-label="Call">
      <header className={css.meta}>
        <span className={css.dot} aria-hidden="true" />
        <span role="status" aria-live="polite">
          {word}
        </span>
        {model ? <span className={css.model}>{model}</span> : null}
      </header>

      <div className={css.body}>
        <div className={css.words}>{items.length ? <Words items={items} /> : <Welcome callOn={callOn} />}</div>
        <div className={css.side}>
          <Notices timers={timers} lists={lists} items={items} />
          <div className={css.sphere}>
            <Orb phase={shown} level={level} />
          </div>
        </div>
      </div>

      <footer className={css.strip}>
        <div className={css.controls}>
          {callOn ? (
            <>
              <Button variant="stage" size="lg" icon={muted ? <MicOff size={18} /> : <Mic size={18} />} label={muted ? "Unmute (M)" : "Mute (M)"} aria-pressed={muted} onClick={onMute} />
              <Button variant="stage" size="lg" icon={<Square size={16} />} label="Stop Atlas speaking (Esc)" onClick={onInterrupt} disabled={phase !== "speaking" && phase !== "thinking"} />
              <Button variant="danger" size="lg" icon={<PhoneOff size={18} />} title="End call (C)" onClick={onCall}>
                End call
              </Button>
            </>
          ) : (
            <Button variant="call" size="lg" icon={<Phone size={18} />} title="Start call (C)" onClick={onCall} disabled={phase === "starting"}>
              Start call
            </Button>
          )}
          <p className={css.hint}>{hint}</p>
        </div>
        <Readouts turns={turns} />
      </footer>
    </section>
  );
}

function Welcome({ callOn }: { callOn: boolean }) {
  return (
    <div className={css.welcome}>
      <h1>{callOn ? "Go ahead." : "Talk to Atlas"}</h1>
      <p className={css.try}>Try “set a timer for ten minutes” or “what's the weather tomorrow?”</p>
    </div>
  );
}

/** The conversation, newest at the bottom and largest; earlier turns step back. */
function Words({ items }: { items: Item[] }) {
  const scroller = useRef<HTMLOListElement>(null);
  const pinned = useRef(true);
  useEffect(() => {
    const el = scroller.current;
    if (el && pinned.current) el.scrollTop = el.scrollHeight;
  }, [items]);
  useEffect(() => {
    const el = scroller.current!;
    const keep = new ResizeObserver(() => {
      if (pinned.current) el.scrollTop = el.scrollHeight;
    });
    keep.observe(el);
    return () => keep.disconnect();
  }, []);
  const lastOf = (kind: Item["kind"]) => items.map((it) => it.kind).lastIndexOf(kind);
  const lastUser = lastOf("user");
  const lastReply = lastOf("assistant");
  return (
    <ol
      className={css.lines}
      ref={scroller}
      aria-live="polite"
      aria-relevant="additions text"
      onScroll={(e) => {
        const el = e.currentTarget;
        pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 48;
      }}
    >
      {items.map((it, i) => {
        const current = i === lastUser || i === lastReply;
        const recent = i >= items.length - 2;
        const cls = [css.line, it.kind === "user" ? css.said : css.reply, current && recent ? css.current : css.earlier].join(" ");
        return it.kind === "user" ? (
          <li key={it.key} className={cls}>
            <span className="visually-hidden">You: </span>
            {it.stop ? "Stop." : it.text}
            {it.final ? null : <span className={css.caret} aria-hidden="true" />}
          </li>
        ) : (
          <li key={it.key} className={cls}>
            <span className="visually-hidden">Atlas: </span>
            <Reply item={it} />
          </li>
        );
      })}
    </ol>
  );
}

function Reply({ item }: { item: AssistantItem }) {
  const { text, heard, interrupted, done } = item;
  const cut = interrupted && heard !== undefined && text.startsWith(heard);
  return (
    <>
      {item.tools.length ? (
        <span className={css.tools}>
          {item.tools.map((t) => (
            <Tool key={t.call} tool={t} />
          ))}
        </span>
      ) : null}
      {cut ? heard : text}
      {cut && text.length > heard!.length ? (
        <s className={css.unheard} title="Cut off: Atlas keeps only the part you heard.">
          {text.slice(heard!.length)}
        </s>
      ) : null}
      {!done ? <span className={css.caret} aria-hidden="true" /> : null}
    </>
  );
}

function Tool({ tool }: { tool: ToolUse }) {
  let args = "";
  try {
    const parsed = JSON.parse(tool.arguments || "{}") as Record<string, unknown>;
    args = Object.entries(parsed)
      .filter(([k, v]) => k !== "action" && (typeof v === "string" || typeof v === "number"))
      .map(([k, v]) => (k === "seconds" && typeof v === "number" ? duration(v) : String(v)))
      .join(" · ");
  } catch {
    args = "";
  }
  const icon = tool.result === undefined ? <LoaderCircle size={12} className={css.spin} /> : tool.result.startsWith("Error") ? <Wrench size={12} /> : <Check size={12} />;
  return (
    <span className={css.tool} title={tool.result}>
      {icon}
      {TOOL_NAMES[tool.name] ?? tool.name}
      {args ? <span className={css.args}>{args}</span> : null}
    </span>
  );
}

/** Timers while they run; a list for a few seconds after Atlas changes it. */
function Notices({ timers, lists, items }: { timers: Timer[]; lists: Record<string, string[]>; items: Item[] }) {
  const [, tick] = useState(0);
  const [changed, setChanged] = useState<string | null>(null);

  useEffect(() => {
    if (!timers.length) return;
    const t = setInterval(() => tick((n) => n + 1), 1000);
    return () => clearInterval(t);
  }, [timers.length]);

  // A list tool call finishing during a live reply names the list that changed; stored
  // conversations reopen without replaying it.
  const last = items.at(-1);
  const call = last?.kind === "assistant" && !last.done ? last.tools.findLast((t) => t.name === "list_items" && t.result !== undefined) : undefined;
  useEffect(() => {
    if (!call) return;
    try {
      const name = (JSON.parse(call.arguments) as { list?: string }).list;
      if (name) setChanged(name);
    } catch {
      // arguments that don't parse name no list
    }
  }, [call]);
  useEffect(() => {
    if (!changed) return;
    const t = setTimeout(() => setChanged(null), 8000);
    return () => clearTimeout(t);
  }, [changed]);

  if (!timers.length && !changed) return null;
  return (
    <aside className={css.notices} aria-label="Timers and lists">
      {timers.map((t) => (
        <div key={t.id} className={css.notice}>
          <TimerIcon size={16} aria-hidden="true" />
          <span>{t.label || "Timer"}</span>
          <time className={css.count}>{clock(t.ends - Date.now() / 1000)}</time>
        </div>
      ))}
      {changed && lists[changed] ? (
        <div className={`${css.notice} ${css.list}`}>
          <ListChecks size={16} aria-hidden="true" />
          <span>{changed}</span>
          <ul>
            {lists[changed].slice(-5).map((x, i) => (
              <li key={i}>{x}</li>
            ))}
          </ul>
        </div>
      ) : null}
    </aside>
  );
}

/** The last reply's timing; the median is in the tooltip. */
function Readouts({ turns }: { turns: Turn[] }) {
  const measured = turns.filter((t) => t.endToSound !== undefined);
  const last = measured.at(-1);
  const sorted = measured.map((t) => t.endToSound!).sort((a, b) => a - b);
  const median = sorted.length ? sorted[Math.floor(sorted.length / 2)] : null;
  const ms = (v: number | undefined) => (v === undefined ? "—" : v < 0 ? "early" : `${v} ms`);
  const cells: [string, string][] = [
    ["Words ready", ms(last?.marks.transcribed)],
    ["First token", ms(last?.marks.first_token)],
    ["First sound", ms(last?.endToSound)],
  ];
  return (
    <dl
      className={css.readouts}
      title={median === null ? "Time from the end of your speech, per reply" : `Median first sound over ${sorted.length} replies: ${median} ms, including the 250 ms pause that ends speech`}
    >
      {cells.map(([label, value]) => (
        <div key={label}>
          <dt>{label}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

function duration(seconds: number): string {
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds % 60);
  return m ? `${m} min${s ? ` ${s} s` : ""}` : `${s} s`;
}

function clock(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const pad = (n: number) => String(n).padStart(2, "0");
  return h ? `${h}:${pad(m)}:${pad(s % 60)}` : `${m}:${pad(s % 60)}`;
}
