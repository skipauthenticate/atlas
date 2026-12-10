// Messages on /api/live. Audio travels as binary frames: up, 16 kHz mono PCM16;
// down, a 4-byte little-endian reply id followed by 24 kHz mono PCM16.

export type ChatMessage =
  | { role: "user"; content: string }
  | { role: "assistant"; content: string | null; tool_calls?: { id: string; function: { name: string; arguments: string } }[] }
  | { role: "tool"; tool_call_id: string; content: string };

/** Milliseconds from the end of the user's speech; negative when speculation got there first. */
export type Marks = Partial<Record<"transcribed" | "adopted" | "first_token" | "first_piece" | "first_audio", number>>;

export type ServerEvent =
  | { type: "ready"; conversation: string | null; sample_rate: number; input_rate: number; messages: ChatMessage[] }
  | { type: "state"; lists: Record<string, string[]>; timers: Timer[] }
  | { type: "conversation"; id: string }
  | { type: "user.partial"; text: string; waiting?: boolean }
  | { type: "user.final"; text: string; kind?: "stop" }
  | { type: "resume"; heard: string }
  | { type: "assistant.start"; id: number }
  | { type: "assistant.delta"; id: number; text: string }
  | { type: "assistant.done"; id: number; marks: Marks }
  | { type: "assistant.cancel"; id: number; retracted?: boolean }
  | { type: "assistant.heard"; id: number; text: string }
  | { type: "tool.call"; id: number; call: string; name: string; arguments: string }
  | { type: "tool.result"; id: number; call: string; result: string }
  | { type: "error"; id?: number; message: string };

export type ClientEvent =
  | { type: "speech.start" }
  | { type: "speech.pause" }
  | { type: "speech.resume" }
  | { type: "speech.end" }
  | { type: "text"; text: string; speak: boolean }
  | { type: "interrupt" }
  | { type: "playback"; id: number; state: "playing" | "ended" | "stopped"; played_ms: number };

export type Timer = { id: number; label: string; ends: number };
