import { Check, LoaderCircle, Wrench } from "lucide-react";
import { useEffect, useRef } from "react";
import type { AssistantItem, Item, ToolUse } from "../live/useLive";
import css from "./Transcript.module.css";

const TOOL_NAMES: Record<string, string> = {
  get_time: "Clock",
  get_weather: "Weather",
  calculate: "Calculator",
  convert_units: "Units",
  timer: "Timer",
  list_items: "Lists",
  web_search: "Web search",
};

const SUGGESTIONS = [
  "What's the weather like tomorrow?",
  "Set a timer for ten minutes for the pasta.",
  "Add oat milk to my shopping list.",
  "What's eighteen percent of 64 dollars?",
];

export function Transcript({ items, onSuggest }: { items: Item[]; onSuggest: (text: string) => void }) {
  const end = useRef<HTMLDivElement>(null);
  const pinned = useRef(true);
  const scroller = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (pinned.current) end.current?.scrollIntoView({ block: "end" });
  }, [items]);

  if (items.length === 0) {
    return (
      <div className={css.empty}>
        <p className="legend">Atlas · voice assistant</p>
        <h1>
          Say <em>something.</em>
        </h1>
        <p className={css.lede}>Start a call and talk the way you would to a person. Pause to think, say “mm-hmm” to let it go on, or talk over it to cut in.</p>
        <ol className={css.suggestions}>
          {SUGGESTIONS.map((s, i) => (
            <li key={s}>
              <button onClick={() => onSuggest(s)}>
                <span className="legend">{String(i + 1).padStart(2, "0")}</span>
                {s}
              </button>
            </li>
          ))}
        </ol>
      </div>
    );
  }

  return (
    <div
      className={css.scroller}
      ref={scroller}
      onScroll={(e) => {
        const el = e.currentTarget;
        pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
      }}
    >
      <ol className={css.list} aria-live="polite" aria-relevant="additions text">
        {items.map((it) =>
          it.kind === "user" ? (
            <li key={it.key} className={`${css.row} ${css.user}`}>
              <span className={`legend ${css.who}`}>You</span>
              <p className={`${css.said} ${it.final ? "" : css.draft}`}>
                {it.stop ? <em>Stop.</em> : it.text}
                {it.final ? null : <span className={css.caret} aria-hidden="true" />}
              </p>
            </li>
          ) : (
            <li key={it.key} className={`${css.row} ${css.assistant}`}>
              <span className={`legend ${css.who}`}>Atlas</span>
              <div>
                <Reply item={it} />
              </div>
            </li>
          ),
        )}
      </ol>
      <div ref={end} />
    </div>
  );
}

function Reply({ item }: { item: AssistantItem }) {
  const { text, heard, interrupted, done } = item;
  const unheard = interrupted && heard !== undefined && text.startsWith(heard) ? text.slice(heard.length) : "";
  return (
    <>
      {item.tools.map((t) => (
        <Tool key={t.call} tool={t} />
      ))}
      <p className={css.speech}>
        {interrupted && heard !== undefined ? heard : text}
        {unheard ? <span className={css.unheard}>{unheard}</span> : null}
        {!done ? <span className={`${css.caret} ${css.voiceCaret}`} aria-hidden="true" /> : null}
      </p>
      {interrupted ? (
        <p className={`legend ${css.note}`} title="Atlas keeps only the part you heard in the conversation.">
          Cut off · kept what you heard
        </p>
      ) : null}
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
    args = tool.arguments;
  }
  const failed = tool.result?.startsWith("Error");
  return (
    <details className={css.tool}>
      <summary>
        {tool.result === undefined ? <LoaderCircle size={13} className={css.spin} /> : failed ? <Wrench size={13} /> : <Check size={13} />}
        <span>{TOOL_NAMES[tool.name] ?? tool.name}</span>
        {args ? <span className={css.args}>{args}</span> : null}
      </summary>
      {tool.result !== undefined ? <pre>{tool.result}</pre> : null}
    </details>
  );
}

function duration(seconds: number): string {
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds % 60);
  return m ? `${m} min${s ? ` ${s} s` : ""}` : `${s} s`;
}
