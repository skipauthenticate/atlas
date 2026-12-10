import type { ReactNode } from "react";
import css from "./misc.module.css";

export function Kbd({ children }: { children: ReactNode }) {
  return <kbd className={css.kbd}>{children}</kbd>;
}

/** A colored dot plus words; color alone never carries the meaning. */
export function Status({ tone, children }: { tone: "ok" | "warn" | "error" | "idle"; children: ReactNode }) {
  return (
    <span className={css.status}>
      <span className={`${css.dot} ${css[tone]}`} aria-hidden="true" />
      {children}
    </span>
  );
}
