import css from "./Switch.module.css";

type Props = { checked: boolean; onChange: (checked: boolean) => void; label: string };

/** A labelled on/off switch; the label stays visible so the state is never a guess. */
export function Switch({ checked, onChange, label }: Props) {
  return (
    <label className={css.switch}>
      <input type="checkbox" role="switch" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span className={css.track} aria-hidden="true" />
      <span>{label}</span>
    </label>
  );
}
