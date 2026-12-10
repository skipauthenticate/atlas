import { Plus, Trash2, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { type ConversationSummary, api } from "../api";
import { Button } from "../ui";
import css from "./History.module.css";

type Props = { open: boolean; active: string | null; onOpen: (id: string | null) => void; onClose: () => void };

/** Past conversations, in a drawer that stays out of the way until asked for. */
export function History({ open, active, onOpen, onClose }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [list, setList] = useState<ConversationSummary[] | null>(null);
  const [confirm, setConfirm] = useState<string | null>(null);

  useEffect(() => {
    const d = dialog.current!;
    if (open && !d.open) {
      d.showModal();
      api.conversations().then(setList, () => setList([]));
    } else if (!open && d.open) d.close();
  }, [open]);

  return (
    <dialog
      ref={dialog}
      className={css.drawer}
      aria-label="Conversations"
      onClose={onClose}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose(); // the backdrop
      }}
    >
      <div className={css.inner}>
        <header className={css.head}>
          <h2>Conversations</h2>
          <Button variant="ghost" size="sm" icon={<X size={16} />} label="Close" onClick={onClose} />
        </header>
        <Button variant="secondary" icon={<Plus size={16} />} onClick={() => onOpen(null)}>
          New conversation
        </Button>
        <ul className={css.list}>
          {(list ?? []).map((c) => (
            <li key={c.id} className={c.id === active ? css.active : undefined}>
              <button className={css.item} onClick={() => onOpen(c.id)} aria-current={c.id === active ? "page" : undefined}>
                <span className={css.title}>{c.title}</span>
                <time>{when(c.updated)}</time>
              </button>
              <Button
                variant="ghost"
                size="sm"
                className={confirm === c.id ? css.confirm : css.trash}
                icon={<Trash2 size={14} />}
                label={confirm === c.id ? "Select again to delete" : "Delete conversation"}
                onBlur={() => setConfirm(null)}
                onClick={async () => {
                  if (confirm !== c.id) return setConfirm(c.id);
                  await api.remove(c.id);
                  setList((l) => (l ?? []).filter((x) => x.id !== c.id));
                  if (c.id === active) onOpen(null);
                }}
              />
            </li>
          ))}
          {list?.length === 0 ? <li className={css.none}>Your conversations appear here after your first call.</li> : null}
        </ul>
      </div>
    </dialog>
  );
}

function when(t: number): string {
  const d = new Date(t * 1000);
  return d.toDateString() === new Date().toDateString()
    ? d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })
    : d.toLocaleDateString([], { month: "short", day: "numeric" });
}
