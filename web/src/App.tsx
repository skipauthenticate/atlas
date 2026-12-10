import { PanelLeftOpen, PanelRight, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { type Health, api } from "./api";
import css from "./App.module.css";
import { Dock } from "./features/Dock";
import { Panel } from "./features/Panel";
import { Sidebar } from "./features/Sidebar";
import { Transcript } from "./features/Transcript";
import { phaseOf, useLive } from "./live/useLive";
import { Button } from "./ui";

const wide = () => matchMedia("(min-width: 1100px)").matches;

export function App() {
  const live = useLive();
  const { state } = live;
  const phase = phaseOf(state);
  const [health, setHealth] = useState<Health | null>(null);
  const [sidebar, setSidebar] = useState(wide);
  const [panel, setPanel] = useState(wide);
  const [tab, setTab] = useState<"now" | "latency">("now");
  const [dismissed, setDismissed] = useState<string | null>(null);
  const composer = useRef<HTMLTextAreaElement>(null);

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
    const typing = (e: KeyboardEvent) => e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLInputElement;
    const down = (e: KeyboardEvent) => {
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
      } else return;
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
  }, [live, state.callOn, state.muted, toggleCall]);

  const problem = providerProblem(health) ?? state.error;

  return (
    <div className={css.app}>
      {sidebar ? (
        <Sidebar
          active={state.conversation}
          refreshKey={state.items.length > 0 && state.conversation}
          health={health}
          onOpen={(id) => {
            if (state.callOn) void live.endCall();
            live.open(id);
            if (!wide()) setSidebar(false);
          }}
          onClose={() => setSidebar(false)}
        />
      ) : null}
      <main className={css.main}>
        <header className={css.bar}>
          {!sidebar ? <Button variant="ghost" size="sm" icon={<PanelLeftOpen size={16} />} label="Show conversations" onClick={() => setSidebar(true)} /> : <span />}
          <span className={css.connection}>{state.connected ? "" : "Reconnecting…"}</span>
          <Button variant="ghost" size="sm" icon={<PanelRight size={16} />} label={panel ? "Hide details" : "Show timers, lists and latency"} aria-pressed={panel} onClick={() => setPanel((p) => !p)} />
        </header>
        {problem && problem !== dismissed ? (
          <div className={css.banner} role="alert">
            <span>{problem}</span>
            <Button variant="ghost" size="sm" icon={<X size={14} />} label="Dismiss" onClick={() => setDismissed(problem)} />
          </div>
        ) : null}
        <Transcript items={state.items} onSuggest={(text) => live.sendText(text, true)} />
        <Dock
          ref={composer}
          phase={phase}
          level={live.level}
          callOn={state.callOn}
          muted={state.muted}
          onCall={toggleCall}
          onMute={() => live.setMuted(!state.muted)}
          onInterrupt={live.interrupt}
          onSend={live.sendText}
        />
      </main>
      {panel ? <Panel tab={tab} onTab={setTab} timers={state.timers} lists={state.lists} turns={state.turns} /> : null}
    </div>
  );
}

function providerProblem(h: Health | null): string | null {
  if (!h) return null;
  if (!h.llm.ok) return `Atlas can't reach the chat model at ${h.llm.url}. Start torch-server there, or set ATLAS_LLM_URL.`;
  if (!h.speech.ok) return `Atlas can't reach the speech service at ${h.speech.url}. Start atlas-speech, or set ATLAS_SPEECH_URL. Typing still works.`;
  return null;
}
