import { Moon, PanelLeftClose, Plus, Sun, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { type ConversationSummary, type Health, api } from "../api";
import { Button, Status } from "../ui";
import css from "./Sidebar.module.css";

type Props = {
  active: string | null;
  refreshKey: unknown;
  health: Health | null;
  onOpen: (id: string | null) => void;
  onClose: () => void;
};

export function Sidebar({ active, refreshKey, health, onOpen, onClose }: Props) {
  const [list, setList] = useState<ConversationSummary[]>([]);
  const [confirm, setConfirm] = useState<string | null>(null);
  const [dark, setDark] = useState(document.documentElement.dataset.theme === "dark");

  useEffect(() => {
    api.conversations().then(setList, () => setList([]));
  }, [refreshKey, active]);

  const theme = () => {
    const next = !dark;
    setDark(next);
    document.documentElement.dataset.theme = next ? "dark" : "light";
    localStorage.setItem("atlas.theme", next ? "dark" : "light");
  };

  return (
    <nav className={css.sidebar} aria-label="Conversations">
      <header className={css.head}>
        <span className={css.brand}>
          <img src="/favicon.svg" alt="" width={22} height={22} />
          <em>Atlas</em>
        </span>
        <Button variant="ghost" size="sm" icon={<PanelLeftClose size={16} />} label="Hide sidebar" onClick={onClose} />
      </header>
      <Button className={css.new} icon={<Plus size={16} />} onClick={() => onOpen(null)}>
        New conversation
      </Button>

      <ul className={css.list}>
        {list.map((c) => (
          <li key={c.id} className={c.id === active ? css.active : undefined}>
            <button className={css.item} onClick={() => onOpen(c.id)} aria-current={c.id === active ? "page" : undefined}>
              <span>{c.title}</span>
              <time className="legend">{when(c.updated)}</time>
            </button>
            <Button
              variant="ghost"
              size="sm"
              className={confirm === c.id ? css.confirm : css.trash}
              icon={<Trash2 size={14} />}
              label={confirm === c.id ? "Click again to delete" : "Delete conversation"}
              onBlur={() => setConfirm(null)}
              onClick={async () => {
                if (confirm !== c.id) return setConfirm(c.id);
                await api.remove(c.id);
                setList((l) => l.filter((x) => x.id !== c.id));
                if (c.id === active) onOpen(null);
              }}
            />
          </li>
        ))}
        {list.length === 0 ? <li className={css.none}>Your conversations appear here.</li> : null}
      </ul>

      <footer className={css.foot}>
        <Status tone={!health ? "idle" : health.llm.ok ? "ok" : "error"}>
          <span className={css.ellipsis} title={health?.llm.url}>
            {health?.llm.ok ? health.llm.model : "Chat model offline"}
          </span>
        </Status>
        <Status tone={!health ? "idle" : health.speech.ok ? "ok" : "error"}>
          <span className={css.ellipsis} title={health?.speech.url}>
            {health?.speech.ok ? `Speech · ${health.speech.streaming ? "streaming" : "batch"}` : "Speech offline"}
          </span>
        </Status>
        <Button variant="ghost" size="sm" icon={dark ? <Sun size={15} /> : <Moon size={15} />} label={dark ? "Light theme" : "Dark theme"} onClick={theme} />
      </footer>
    </nav>
  );
}

function when(t: number): string {
  const d = new Date(t * 1000);
  const today = new Date();
  return d.toDateString() === today.toDateString()
    ? d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })
    : d.toLocaleDateString([], { month: "short", day: "numeric" });
}
