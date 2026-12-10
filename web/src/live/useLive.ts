// The live conversation: one WebSocket, the microphone, the player, and the state the UI renders.

import { useCallback, useEffect, useReducer, useRef } from "react";
import { type Mic, startMic } from "./mic";
import { Player } from "./player";
import type { ChatMessage, ClientEvent, Marks, ServerEvent, Timer } from "./protocol";

export type ToolUse = { call: string; name: string; arguments: string; result?: string };
export type UserItem = { kind: "user"; key: string; text: string; final: boolean; stop?: boolean };
export type AssistantItem = {
  kind: "assistant";
  key: string;
  id: number;
  text: string;
  done: boolean;
  interrupted: boolean;
  heard?: string;
  tools: ToolUse[];
};
export type Item = UserItem | AssistantItem;

export type Turn = { id: number; marks: Marks; endToSound?: number };

/** What the user should understand at a glance. */
export type Phase = "off" | "starting" | "listening" | "hearing" | "waiting" | "thinking" | "speaking";

export type LiveState = {
  connected: boolean;
  conversation: string | null;
  items: Item[];
  lists: Record<string, string[]>;
  timers: Timer[];
  callOn: boolean;
  starting: boolean;
  muted: boolean;
  hearing: boolean; // the browser detects speech
  waiting: boolean; // the server is giving the user time to continue
  thinking: boolean; // a reply is being prepared
  speaking: boolean; // reply audio is playing
  error: string | null;
  turns: Turn[];
};

type Action =
  | { type: "server"; event: ServerEvent }
  | { type: "set"; patch: Partial<LiveState> }
  | { type: "sound"; id: number; endToSound: number };

const initial: LiveState = {
  connected: false,
  conversation: null,
  items: [],
  lists: {},
  timers: [],
  callOn: false,
  starting: false,
  muted: false,
  hearing: false,
  waiting: false,
  thinking: false,
  speaking: false,
  error: null,
  turns: [],
};

let keys = 0;
const key = () => `i${++keys}`;

/** Stored messages back into transcript items. */
function fromMessages(messages: ChatMessage[]): Item[] {
  const items: Item[] = [];
  let reply: AssistantItem | null = null;
  for (const m of messages) {
    if (m.role === "user") {
      items.push({ kind: "user", key: key(), text: m.content, final: true });
      reply = null;
    } else if (m.role === "assistant") {
      if (!reply) {
        reply = { kind: "assistant", key: key(), id: -1, text: "", done: true, interrupted: false, tools: [] };
        items.push(reply);
      }
      const text = m.content ?? "";
      if (text.endsWith(" —") || text === "—") {
        reply.interrupted = true;
        reply.heard = text.replace(/\s*—$/, "");
      }
      reply.text += (reply.text && text ? " " : "") + text.replace(/\s*—$/, "");
      for (const c of m.tool_calls ?? []) reply.tools.push({ call: c.id, name: c.function.name, arguments: c.function.arguments });
    } else if (reply) {
      const t = reply.tools.find((x) => x.call === m.tool_call_id);
      if (t) t.result = m.content;
    }
  }
  return items;
}

function updateReply(items: Item[], id: number, f: (r: AssistantItem) => AssistantItem): Item[] {
  return items.map((it) => (it.kind === "assistant" && it.id === id ? f(it) : it));
}

function reduce(s: LiveState, a: Action): LiveState {
  if (a.type === "set") return { ...s, ...a.patch };
  if (a.type === "sound") return { ...s, turns: s.turns.map((t) => (t.id === a.id ? { ...t, endToSound: a.endToSound } : t)) };
  const e = a.event;
  switch (e.type) {
    case "ready":
      return { ...s, connected: true, conversation: e.conversation, items: fromMessages(e.messages), error: null };
    case "state":
      return { ...s, lists: e.lists, timers: e.timers };
    case "conversation":
      return { ...s, conversation: e.id };
    case "user.partial": {
      const last = s.items.at(-1);
      const draft: UserItem = { kind: "user", key: last?.kind === "user" && !last.final ? last.key : key(), text: e.text, final: false };
      const items = last?.kind === "user" && !last.final ? [...s.items.slice(0, -1), draft] : [...s.items, draft];
      return { ...s, items: e.text ? items : items.slice(0, -1), waiting: !!e.waiting };
    }
    case "user.final": {
      const last = s.items.at(-1);
      const item: UserItem = { kind: "user", key: last?.kind === "user" && !last.final ? last.key : key(), text: e.text, final: true, stop: e.kind === "stop" };
      const items = last?.kind === "user" && !last.final ? [...s.items.slice(0, -1), item] : [...s.items, item];
      return { ...s, items, waiting: false, thinking: e.kind !== "stop" };
    }
    case "resume":
      return { ...s, items: s.items.at(-1)?.kind === "user" && !(s.items.at(-1) as UserItem).final ? s.items.slice(0, -1) : s.items };
    case "assistant.start": {
      // A user draft still open (an announcement started) stays below the reply.
      const reply: AssistantItem = { kind: "assistant", key: key(), id: e.id, text: "", done: false, interrupted: false, tools: [] };
      return { ...s, items: [...s.items, reply], turns: [...s.turns.slice(-49), { id: e.id, marks: {} }] };
    }
    case "assistant.delta":
      return { ...s, items: updateReply(s.items, e.id, (r) => ({ ...r, text: r.text + e.text })) };
    case "tool.call":
      return { ...s, items: updateReply(s.items, e.id, (r) => ({ ...r, tools: [...r.tools, { call: e.call, name: e.name, arguments: e.arguments }] })) };
    case "tool.result":
      return { ...s, items: updateReply(s.items, e.id, (r) => ({ ...r, tools: r.tools.map((t) => (t.call === e.call ? { ...t, result: e.result } : t)) })) };
    case "assistant.done":
      return {
        ...s,
        thinking: false,
        items: updateReply(s.items, e.id, (r) => ({ ...r, done: true })),
        turns: s.turns.map((t) => (t.id === e.id ? { ...t, marks: e.marks } : t)),
      };
    case "assistant.cancel":
      return {
        ...s,
        thinking: false,
        items: e.retracted
          ? s.items.filter((it) => !(it.kind === "assistant" && it.id === e.id))
          : updateReply(s.items, e.id, (r) => ({ ...r, done: true, interrupted: true })),
      };
    case "assistant.heard":
      return { ...s, items: updateReply(s.items, e.id, (r) => ({ ...r, heard: e.text })) };
    case "error":
      return { ...s, thinking: false, error: e.message };
  }
}

export function phaseOf(s: LiveState): Phase {
  if (s.starting) return "starting";
  if (s.speaking) return "speaking";
  if (!s.callOn) return s.thinking ? "thinking" : "off";
  if (s.hearing) return "hearing";
  if (s.waiting) return "waiting";
  if (s.thinking) return "thinking";
  return "listening";
}

export function useLive() {
  const [state, dispatch] = useReducer(reduce, initial);
  const socket = useRef<WebSocket | null>(null);
  const player = useRef<Player | null>(null);
  const mic = useRef<Mic | null>(null);
  const level = useRef(0); // read by the orb every frame; kept out of React state
  const speechEndAt = useRef(0);
  const conversation = useRef<string | null>(null);
  const callOn = useRef(false);

  const send = useCallback((e: ClientEvent) => {
    if (socket.current?.readyState === WebSocket.OPEN) socket.current.send(JSON.stringify(e));
  }, []);

  const ensurePlayer = useCallback(() => {
    if (!player.current) {
      player.current = new Player(
        24000,
        (id, st, played) => {
          dispatch({ type: "set", patch: { speaking: st === "playing" } });
          send({ type: "playback", id, state: st, played_ms: played });
        },
        (id, at) => {
          if (speechEndAt.current) dispatch({ type: "sound", id, endToSound: Math.round(at - speechEndAt.current) });
        },
      );
    }
    void player.current.ctx.resume();
    return player.current;
  }, [send]);

  const connect = useCallback(
    (id: string | null) => {
      socket.current?.close();
      conversation.current = id;
      const url = new URL("/api/live", location.href);
      url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
      if (id) url.searchParams.set("conversation", id);
      const ws = new WebSocket(url);
      ws.binaryType = "arraybuffer";
      socket.current = ws;
      ws.onmessage = (m) => {
        if (typeof m.data !== "string") {
          const id = new DataView(m.data).getUint32(0, true);
          player.current?.push(id, new Int16Array(m.data, 4));
          return;
        }
        const event = JSON.parse(m.data) as ServerEvent;
        if (event.type === "assistant.cancel") player.current?.stop(event.id);
        if (event.type === "assistant.done") player.current?.finish(event.id);
        if (event.type === "resume") player.current?.duck(false);
        if (event.type === "conversation") conversation.current = event.id;
        dispatch({ type: "server", event });
      };
      ws.onclose = () => {
        if (socket.current !== ws) return;
        dispatch({ type: "set", patch: { connected: false } });
        setTimeout(() => socket.current === ws && connect(conversation.current), 1500);
      };
    },
    [],
  );

  useEffect(() => {
    connect(null);
    return () => {
      const ws = socket.current;
      socket.current = null;
      ws?.close();
    };
  }, [connect]);

  const startCall = useCallback(async () => {
    if (callOn.current) return;
    const p = ensurePlayer();
    dispatch({ type: "set", patch: { starting: true, error: null } });
    try {
      mic.current = await startMic({
        frame: (pcm) => socket.current?.readyState === WebSocket.OPEN && socket.current.send(pcm),
        speechStart: () => {
          if (p.playing) p.duck(true); // lower our voice at once; the server decides if this is a real interruption
          dispatch({ type: "set", patch: { hearing: true } });
          send({ type: "speech.start" });
        },
        speechPause: () => send({ type: "speech.pause" }),
        speechResume: () => send({ type: "speech.resume" }),
        speechEnd: () => {
          speechEndAt.current = performance.now();
          dispatch({ type: "set", patch: { hearing: false } });
          send({ type: "speech.end" });
          window.setTimeout(() => p.duck(false), 1500); // in case the server says nothing
        },
        level: (rms) => (level.current = rms),
      });
      callOn.current = true;
      dispatch({ type: "set", patch: { callOn: true, starting: false, muted: false } });
    } catch (err) {
      const denied = err instanceof DOMException && err.name === "NotAllowedError";
      dispatch({
        type: "set",
        patch: {
          starting: false,
          error: denied
            ? "Microphone access is blocked. Allow it in the browser's site settings, then start the call again."
            : `The microphone could not start: ${String(err)}`,
        },
      });
    }
  }, [ensurePlayer, send]);

  const endCall = useCallback(async () => {
    callOn.current = false;
    await mic.current?.stop();
    mic.current = null;
    level.current = 0;
    player.current?.stop();
    send({ type: "interrupt" });
    dispatch({ type: "set", patch: { callOn: false, hearing: false, waiting: false, speaking: false } });
  }, [send]);

  const setMuted = useCallback((muted: boolean) => {
    mic.current?.setMuted(muted);
    dispatch({ type: "set", patch: { muted } });
  }, []);

  const pushToTalk = useCallback((down: boolean) => mic.current?.pushToTalk(down), []);

  const interrupt = useCallback(() => {
    player.current?.stop();
    send({ type: "interrupt" });
  }, [send]);

  const sendText = useCallback(
    (text: string, speak: boolean) => {
      if (speak) ensurePlayer();
      speechEndAt.current = performance.now();
      send({ type: "text", text, speak });
    },
    [ensurePlayer, send],
  );

  const open = useCallback(
    (id: string | null) => {
      player.current?.stop();
      dispatch({ type: "set", patch: { items: [], turns: [], thinking: false, waiting: false } });
      connect(id);
    },
    [connect],
  );

  return { state, level, startCall, endCall, setMuted, pushToTalk, interrupt, sendText, open };
}
