import type { ButtonHTMLAttributes, ReactNode } from "react";
import css from "./Button.module.css";

type Props = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "call" | "primary" | "secondary" | "ghost" | "danger" | "stage";
  size?: "sm" | "md" | "lg";
  icon?: ReactNode;
  /** Icon-only buttons need a label for screen readers; it also shows as a tooltip. */
  label?: string;
};

export function Button({ variant = "secondary", size = "md", icon, label, children, className, ...rest }: Props) {
  const iconOnly = !children;
  return (
    <button
      type="button"
      aria-label={iconOnly ? label : undefined}
      title={label}
      className={[css.button, css[variant], css[size], iconOnly && css.iconOnly, className].filter(Boolean).join(" ")}
      {...rest}
    >
      {icon}
      {children}
    </button>
  );
}
