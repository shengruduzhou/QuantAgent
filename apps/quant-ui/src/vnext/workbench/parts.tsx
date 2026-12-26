import { Fragment, useRef, type ReactNode } from "react";
import { Copy } from "@phosphor-icons/react";
import { t } from "../../i18n";
import { useCopy } from "./useCopy";

/** One fact about the subject: label on the left, value and its caveat on the right. */
export function Fact({ label, children }: { label: ReactNode; children: ReactNode }): JSX.Element {
  return <div><dt>{label}</dt><dd>{children}</dd></div>;
}

/** A command as it is typed into a terminal, with a button that copies it. Where the browser does not let us, it is selected instead. No line breaks inside an option. */
export function Command({ children }: { children: string }): JSX.Element {
  const text = useRef<HTMLElement>(null);
  const [copied, copy] = useCopy();
  const press = async (): Promise<void> => {
    if (!(await copy(children)) && text.current) window.getSelection()?.selectAllChildren(text.current);
  };
  return (
    <span className="atlas-command">
      <code ref={text}>{children.split(/(--\S+)/).map((part, index) => (index % 2 ? <span key={index}>{part}</span> : part))}</code>
      <button type="button" className="atlas-action" onClick={() => void press()}><Copy size={14} aria-hidden="true" />{t("复制")}</button>
      <small role="status">{!copied ? null : copied.done ? t("已复制") : t("浏览器不让复制。命令已经选中，请按 Ctrl+C。")}</small>
    </span>
  );
}

/** A sentence in which no line breaks inside a day. */
export function Days({ children }: { children: string }): JSX.Element {
  return <>{children.split(/(\d{4}-\d\d-\d\d)/).map((part, index) => (index % 2 ? <time key={index}>{part}</time> : part))}</>;
}

/** A path or code. A narrow column breaks it after "/" or "_" and not inside a word; copied, it is unchanged. */
export function Path({ children }: { children: string }): JSX.Element {
  return <code>{(children.match(/[^/_]+[/_]*|[/_]+/g) ?? []).map((part, index) => <Fragment key={index}>{index ? <wbr /> : null}{part}</Fragment>)}</code>;
}
