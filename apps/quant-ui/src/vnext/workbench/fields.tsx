import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { t } from "../../i18n";
import { minus } from "../../utils/format";

/** Label, one control and an optional hint. The control receives the id it must carry. */
export function Field({ label, hint, wrong, wide, children }: {
  label: string;
  hint?: ReactNode;
  /** why the text in the control does not count; stands in place of the hint */
  wrong?: ReactNode;
  wide?: boolean;
  children: (control: { id: string; "aria-describedby"?: string; "aria-invalid"?: true }) => ReactNode;
}): JSX.Element {
  const id = useId();
  const note = wrong ? <span className="atlas-wrong">{wrong}</span> : hint;
  return (
    <div className="atlas-field" data-wide={wide || undefined}>
      <label htmlFor={id}>{label}</label>
      {children({ id, "aria-describedby": note ? `${id}-hint` : undefined, "aria-invalid": wrong ? true : undefined })}
      {note ? <small id={`${id}-hint`}>{note}</small> : null}
    </div>
  );
}

/** Asked before anything starts: a field near the button whose text does not count gets the focus, and the answer is no. */
export function allRight(button: Element): boolean {
  const field = button.closest(".atlas-split")?.querySelector<HTMLElement>('[aria-invalid="true"]');
  field?.closest("details")?.setAttribute("open", "");
  field?.focus();
  return !field;
}

/**
 * Numbers and paths reach the page on blur or Enter, never half-typed; a text of
 * several lines does so half a second after the last key. `parse` returns null for
 * text it does not accept: that text stays, `refusal` says why it does not count, and
 * the page keeps its last value. `allRight` lets nothing start in the meantime.
 */
export function TextField({ label, hint, wide, value, onCommit, parse = (text) => text, refusal, rows, code, placeholder, inputMode }: {
  label: string;
  hint?: ReactNode;
  wide?: boolean;
  value: string;
  onCommit: (text: string) => void;
  parse?: (text: string) => string | null;
  refusal?: string;
  rows?: number;
  code?: boolean;
  placeholder?: string;
  inputMode?: "decimal";
}): JSX.Element {
  const [typed, setTyped] = useState<string | null>(null);
  const [refused, setRefused] = useState<{ text: string; kept: string } | null>(null);
  const standing = typed === null && refused?.kept === value ? refused.text : null; // another value from the page replaces it
  const pause = useRef<number>(undefined);
  useEffect(() => () => window.clearTimeout(pause.current), []);
  const save = (text: string): void => {
    window.clearTimeout(pause.current);
    const next = parse(text.trim());
    if (next !== null && next !== value) onCommit(next);
  };
  const commit = (): void => {
    if (typed === null) return;
    save(typed);
    setRefused(parse(typed.trim()) === null ? { text: typed, kept: value } : null);
    setTyped(null);
  };
  const write = (text: string): void => {
    setTyped(text);
    window.clearTimeout(pause.current);
    pause.current = window.setTimeout(() => save(text), 500);
  };
  return (
    <Field label={label} hint={hint} wrong={standing === null ? null : <span role="alert">{refusal}</span>} wide={wide}>
      {(control) => {
        const shared = {
          ...control, placeholder, className: code ? "mono" : undefined, spellCheck: code ? false : undefined,
          value: typed ?? standing ?? value, onBlur: commit,
        };
        return rows
          ? <textarea {...shared} rows={rows} onChange={(event) => write(event.target.value)} />
          : <input {...shared} inputMode={inputMode} onChange={(event) => setTyped(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter") commit(); }} />;
      }}
    </Field>
  );
}

const inRange = (value: number, min: number, max: number): boolean => Number.isFinite(value) && value >= min && value <= max;
const short = (value: number): string => String(Number(value.toFixed(6)));

/** A bounded number. `percent` shows 6 for 0.06. */
export function NumberField({ label, hint, value, min, max, percent, whole, onCommit }: {
  label: string;
  hint?: ReactNode;
  value: number;
  min: number;
  max: number;
  percent?: boolean;
  whole?: boolean;
  onCommit: (value: number) => void;
}): JSX.Element {
  const scale = percent ? 100 : 1;
  const range = t("{0} 到 {1}", minus(short(min * scale)), minus(short(max * scale)));
  const kept = minus(short(value * scale));
  return (
    <TextField
      label={percent ? t("{0}（%）", label) : label} hint={hint ?? range} inputMode="decimal" value={short(value * scale)}
      refusal={whole ? t("没有采用：要填 {0} 的整数。现在用的仍是 {1}。", range, kept) : t("没有采用：要填 {0} 的数。现在用的仍是 {1}。", range, kept)}
      parse={(text) => (text && inRange(Number(text) / scale, min, max) && (!whole || Number.isInteger(Number(text))) ? short(Number(text)) : null)}
      onCommit={(text) => onCommit(Number(short(Number(text) / scale)))}
    />
  );
}

/** Several bounded numbers, separated by commas or spaces. One entry outside the range, and none of them counts. */
export function NumbersField({ label, hint, values, min, max, whole, onCommit }: {
  label: string;
  hint?: ReactNode;
  values: number[];
  min: number;
  max: number;
  whole?: boolean;
  onCommit: (values: number[]) => void;
}): JSX.Element {
  const read = (text: string): number[] => [...new Set(text.split(/[\s,，、]+/).filter(Boolean).map(Number))].sort((a, b) => a - b);
  const range = t("{0} 到 {1}", minus(short(min)), minus(short(max)));
  return (
    <TextField
      label={label} hint={hint} value={values.join(", ")}
      refusal={whole ? t("没有采用：每个都要填 {0} 的整数，用逗号隔开。现在用的仍是 {1}。", range, values.join(", ")) : t("没有采用：每个都要填 {0} 的数，用逗号隔开。现在用的仍是 {1}。", range, values.join(", "))}
      parse={(text) => (read(text).length && read(text).every((value) => inRange(value, min, max) && (!whole || Number.isInteger(value))) ? read(text).join(", ") : null)}
      onCommit={(text) => onCommit(read(text))}
    />
  );
}

export function SelectField<T extends string>({ label, hint, value, options, onChange }: {
  label: string;
  hint?: ReactNode;
  value: T;
  options: ReadonlyArray<readonly [T, string]>;
  onChange: (value: T) => void;
}): JSX.Element {
  return (
    <Field label={label} hint={hint}>
      {(control) => (
        <select {...control} value={value} onChange={(event) => onChange(event.target.value as T)}>
          {options.map(([id, text]) => <option key={id} value={id}>{text}</option>)}
        </select>
      )}
    </Field>
  );
}
