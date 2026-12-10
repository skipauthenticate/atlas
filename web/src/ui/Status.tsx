import type { ReactNode } from "react";
import css from "./misc.module.css";

/** A coloured dot plus words; colour alone never carries the meaning. */
export function Status({ tone, children }: { tone: "ok" | "error" | "idle"; children: ReactNode }) {
  return (
    <span className={css.status}>
      <span className={`${css.dot} ${css[tone]}`} aria-hidden="true" />
      {children}
    </span>
  );
}
