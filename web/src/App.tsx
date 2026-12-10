import { ArrowUp, AudioLines, History as HistoryIcon, Moon, Sun, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { type Health, api } from "./api";
import css from "./App.module.css";
import { History } from "./features/History";
import { Stage } from "./features/Stage";
import { phaseOf, useLive } from "./live/useLive";
import { Button, Status } from "./ui";

export function App() {
  const live = useLive();
  const { state } = live;
  const phase = phaseOf(state);
  const [health, setHealth] = useState<Health | null>(null);
  const [history, setHistory] = useState(false);
  const [dismissed, setDismissed] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [dark, setDark] = useState(document.documentElement.dataset.theme === "dark");
  const composer = useRef<HTMLInputElement>(null);

  // Check the providers now, and keep checking while one is down.
  useEffect(() => {
    let timer: number;
    const check = () =>
      api.health().then(
        (h) => {
          setHealth(h);
          if (!h.ok) timer = window.setTimeout(check, 5000);
        },
        () => (timer = window.setTimeout(check, 5000)),
      );
    check();
    return () => clearTimeout(timer);
  }, [state.connected]);

  const toggleCall = useCallback(() => (state.callOn ? live.endCall() : live.startCall()), [state.callOn, live]);

  // Keyboard: C call, M mute, Esc stop, / type, hold Space to talk while muted.
  useEffect(() => {
    const typing = (e: KeyboardEvent) => e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement;
    const down = (e: KeyboardEvent) => {
      if (history) return;
      if (e.key === "Escape") return live.interrupt();
      if (typing(e) || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "c") toggleCall();
      else if (e.key === "m" && state.callOn) live.setMuted(!state.muted);
      else if (e.key === "/") {
        e.preventDefault();
        composer.current?.focus();
      } else if (e.code === "Space" && state.callOn && state.muted && !e.repeat) {
        e.preventDefault();
        live.pushToTalk(true);
      }
    };
    const up = (e: KeyboardEvent) => {
      if (e.code === "Space" && state.callOn && state.muted && !typing(e)) live.pushToTalk(false);
    };
    addEventListener("keydown", down);
    addEventListener("keyup", up);
    return () => {
      removeEventListener("keydown", down);
      removeEventListener("keyup", up);
    };
  }, [live, history, state.callOn, state.muted, toggleCall]);

  const problem = providerProblem(health) ?? state.error;
  const send = () => {
    const text = draft.trim();
    if (!text) return;
    live.sendText(text, state.callOn); // spoken during a call, text only otherwise
    setDraft("");
  };
  const theme = () => {
    const next = dark ? "light" : "dark";
    setDark(!dark);
    document.documentElement.dataset.theme = next;
    localStorage.setItem("atlas.theme", next);
  };

  return (
    <div className={css.app}>
      <header className={css.bar}>
        <span className={css.brand}>
          <span className={css.mark} aria-hidden="true">
            <AudioLines size={16} />
          </span>
          Atlas
        </span>
        <Button variant="ghost" size="sm" icon={<HistoryIcon size={16} />} onClick={() => setHistory(true)}>
          History
        </Button>
        <span className={css.spacer}>{state.connected ? null : <span className={css.reconnect}>Reconnecting…</span>}</span>
        <span className={css.providers} title={health ? `Chat model: ${health.llm.url}\nSpeech: ${health.speech.url}` : undefined}>
          <Status tone={!health ? "idle" : health.llm.ok && health.speech.ok ? "ok" : "error"}>
            {!health ? "Checking…" : health.llm.ok && health.speech.ok ? "Connected" : "Provider offline"}
          </Status>
        </span>
        <Button variant="ghost" size="sm" icon={dark ? <Sun size={16} /> : <Moon size={16} />} label={dark ? "Light theme" : "Dark theme"} onClick={theme} />
      </header>

      <main className={css.main}>
        {problem && problem !== dismissed ? (
          <div className={css.alert} role="alert">
            <span>{problem}</span>
            <Button variant="ghost" size="sm" icon={<X size={14} />} label="Dismiss" onClick={() => setDismissed(problem)} />
          </div>
        ) : null}
        <Stage
          phase={phase}
          level={live.level}
          callOn={state.callOn}
          muted={state.muted}
          model={health?.llm.ok ? (health.llm.model ?? null) : null}
          items={state.items}
          turns={state.turns}
          timers={state.timers}
          lists={state.lists}
          onCall={toggleCall}
          onMute={() => live.setMuted(!state.muted)}
          onInterrupt={live.interrupt}
        />
        <form
          className={css.composer}
          onSubmit={(e) => {
            e.preventDefault();
            send();
          }}
        >
          <input
            ref={composer}
            value={draft}
            placeholder={state.callOn ? "Type instead of speaking…" : "Message Atlas…"}
            aria-label="Message Atlas"
            onChange={(e) => setDraft(e.target.value)}
          />
          <Button type="submit" variant="primary" icon={<ArrowUp size={16} />} label="Send" disabled={!draft.trim()} />
        </form>
      </main>

      <History
        open={history}
        active={state.conversation}
        onOpen={(id) => {
          if (state.callOn) void live.endCall();
          live.open(id);
          setHistory(false);
        }}
        onClose={() => setHistory(false)}
      />
    </div>
  );
}

function providerProblem(h: Health | null): string | null {
  if (!h) return null;
  if (!h.llm.ok) return `Atlas can't reach the chat model at ${h.llm.url}. Start torch-server there, or set ATLAS_LLM_URL.`;
  if (!h.speech.ok) return `Atlas can't reach the speech service at ${h.speech.url}. Start atlas-speech, or set ATLAS_SPEECH_URL. Typing still works.`;
  return null;
}
