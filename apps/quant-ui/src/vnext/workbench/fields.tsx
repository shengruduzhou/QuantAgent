import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { t } from "../../i18n";
import { minus } from "../../utils/format";

/** Label, one control and an optional hint. The control receives the id it must carry. */
export function Field({ label, hint, wide, children }: {
  label: string;
  hint?: ReactNode;
  wide?: boolean;
  children: (control: { id: string; "aria-describedby"?: string }) => ReactNode;
}): JSX.Element {
  const id = useId();
  return (
    <div className="atlas-field" data-wide={wide || undefined}>
      <label htmlFor={id}>{label}</label>
      {children({ id, "aria-describedby": hint ? `${id}-hint` : undefined })}
      {hint ? <small id={`${id}-hint`}>{hint}</small> : null}
    </div>
  );
}

/**
 * Numbers and paths reach the page on blur or Enter, never half-typed; a text of
 * several lines does so half a second after the last key. `parse` returns null for
 * text it does not accept, and the field goes back to its last value.
 */
export function TextField({ label, hint, wide, value, onCommit, parse = (text) => text, rows, code, placeholder, inputMode }: {
  label: string;
  hint?: ReactNode;
  wide?: boolean;
  value: string;
  onCommit: (text: string) => void;
  parse?: (text: string) => string | null;
  rows?: number;
  code?: boolean;
  placeholder?: string;
  inputMode?: "decimal";
}): JSX.Element {
  const [typed, setTyped] = useState<string | null>(null);
  const pause = useRef<number>(undefined);
  useEffect(() => () => window.clearTimeout(pause.current), []);
  const save = (text: string | null): void => {
    window.clearTimeout(pause.current);
    const next = text === null ? null : parse(text.trim());
    if (next !== null && next !== value) onCommit(next);
  };
  const commit = (): void => {
    save(typed);
    setTyped(null);
  };
  const write = (text: string): void => {
    setTyped(text);
    window.clearTimeout(pause.current);
    pause.current = window.setTimeout(() => save(text), 500);
  };
  return (
    <Field label={label} hint={hint} wide={wide}>
      {(control) => {
        const shared = {
          ...control, placeholder, className: code ? "mono" : undefined, spellCheck: code ? false : undefined,
          value: typed ?? value, onBlur: commit,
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

/** A bounded number. `percent` shows 6 for 0.06. Text outside the range is not accepted. */
export function NumberField({ label, hint, value, min, max, percent, onCommit }: {
  label: string;
  hint?: ReactNode;
  value: number;
  min: number;
  max: number;
  percent?: boolean;
  onCommit: (value: number) => void;
}): JSX.Element {
  const scale = percent ? 100 : 1;
  const range = t("{0} 到 {1}", minus(short(min * scale)), minus(short(max * scale)));
  return (
    <TextField
      label={percent ? t("{0}（%）", label) : label} hint={hint ?? range} inputMode="decimal" value={short(value * scale)}
      parse={(text) => (text && inRange(Number(text) / scale, min, max) ? short(Number(text)) : null)}
      onCommit={(text) => onCommit(Number(short(Number(text) / scale)))}
    />
  );
}

/** Several bounded numbers, separated by commas or spaces. Entries outside the range are dropped. */
export function NumbersField({ label, hint, values, min, max, onCommit }: {
  label: string;
  hint?: ReactNode;
  values: number[];
  min: number;
  max: number;
  onCommit: (values: number[]) => void;
}): JSX.Element {
  const read = (text: string): number[] => [...new Set(text.split(/[\s,，、]+/).filter(Boolean).map(Number).filter((value) => inRange(value, min, max)))].sort((a, b) => a - b);
  return (
    <TextField
      label={label} hint={hint} value={values.join(", ")}
      parse={(text) => (read(text).length ? read(text).join(", ") : null)}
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
