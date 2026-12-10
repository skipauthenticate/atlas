// The small REST surface next to the live socket.

export type Health = {
  version: string;
  ok: boolean;
  llm: { ok: boolean; url: string; model?: string; error?: string };
  speech: { ok: boolean; url: string; stt_model?: string; tts_model?: string; streaming?: boolean; error?: string };
  tools: string[];
};
export type ConversationSummary = { id: string; title: string; updated: number };

async function json<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(path, init);
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
  return r.status === 204 ? (undefined as T) : r.json();
}

export const api = {
  health: () => json<Health>("/api/health"),
  conversations: () => json<ConversationSummary[]>("/api/conversations"),
  remove: (id: string) => json<void>(`/api/conversations/${id}`, { method: "DELETE" }),
};
