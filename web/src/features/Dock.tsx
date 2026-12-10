import { ArrowUp, Mic, MicOff, Phone, PhoneOff, Square } from "lucide-react";
import { type MutableRefObject, forwardRef, useState } from "react";
import type { Phase } from "../live/useLive";
import { Button, Kbd, Switch } from "../ui";
import css from "./Dock.module.css";
import { Orb } from "./Orb";

const PHASE_TEXT: Record<Phase, [string, string]> = {
  off: ["Ready.", "Start a call to talk, or type below."],
  starting: ["Starting…", "Allow the microphone if the browser asks."],
  listening: ["Listening.", "Speak whenever you like."],
  hearing: ["Hearing you.", "Pause when you're done."],
  waiting: ["Go on…", "That sounded unfinished, so Atlas is waiting."],
  thinking: ["Thinking.", "Talk to change your request."],
  speaking: ["Speaking.", "Talk over Atlas to cut in, or say “stop”."],
};

type Props = {
  phase: Phase;
  level: MutableRefObject<number>;
  callOn: boolean;
  muted: boolean;
  onCall: () => void;
  onMute: () => void;
  onInterrupt: () => void;
  onSend: (text: string, speak: boolean) => void;
};

export const Dock = forwardRef<HTMLTextAreaElement, Props>(function Dock(
  { phase, level, callOn, muted, onCall, onMute, onInterrupt, onSend },
  composer,
) {
  const [draft, setDraft] = useState("");
  const [speak, setSpeak] = useState(() => localStorage.getItem("atlas.speakTyped") !== "false");
  const [title, hint] = muted && callOn ? ["Muted", "Hold Space to talk, or unmute."] : PHASE_TEXT[phase];
  const submit = () => {
    const text = draft.trim();
    if (!text) return;
    onSend(text, callOn || speak);
    setDraft("");
  };

  return (
    <section className={css.dock} aria-label="Call">
      <div className={css.call}>
        <Orb phase={muted && callOn ? "off" : phase} level={level} onClick={onCall} />
        <div className={css.status} role="status" aria-live="polite">
          <strong data-phase={muted && callOn ? "muted" : phase}>{title}</strong>
          <span>{hint}</span>
        </div>
        <div className={css.controls}>
          {callOn ? (
            <>
              <Button size="lg" icon={muted ? <MicOff size={18} /> : <Mic size={18} />} label={muted ? "Unmute (M)" : "Mute (M)"} aria-pressed={muted} onClick={onMute} />
              <Button size="lg" icon={<Square size={16} />} label="Stop speaking (Esc)" onClick={onInterrupt} disabled={phase !== "speaking" && phase !== "thinking"} />
              <Button size="lg" variant="danger" icon={<PhoneOff size={18} />} onClick={onCall}>
                End
              </Button>
            </>
          ) : (
            <Button size="lg" variant="primary" icon={<Phone size={18} />} onClick={onCall} disabled={phase === "starting"}>
              Start call
            </Button>
          )}
        </div>
      </div>

      <form
        className={css.composer}
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
      >
        <textarea
          ref={composer}
          rows={1}
          value={draft}
          placeholder={callOn ? "Type instead of speaking…" : "Message Atlas…"}
          aria-label="Message"
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              submit();
            }
          }}
        />
        <Button type="submit" variant="primary" icon={<ArrowUp size={16} />} label="Send (Enter)" disabled={!draft.trim()} />
      </form>
      <div className={css.footer}>
        {callOn ? (
          <span>Replies are spoken during a call.</span>
        ) : (
          <Switch
            checked={speak}
            onChange={(v) => {
              setSpeak(v);
              localStorage.setItem("atlas.speakTyped", String(v));
            }}
            label="Speak replies to typed messages"
          />
        )}
        <span className={css.keys}>
          <Kbd>C</Kbd> call <Kbd>M</Kbd> mute <Kbd>Esc</Kbd> stop <Kbd>/</Kbd> type
        </span>
      </div>
    </section>
  );
});
