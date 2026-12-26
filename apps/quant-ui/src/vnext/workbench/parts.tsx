import { Fragment, type ReactNode } from "react";

/** One fact about the subject: label on the left, value and its caveat on the right. */
export function Fact({ label, children }: { label: ReactNode; children: ReactNode }): JSX.Element {
  return <div><dt>{label}</dt><dd>{children}</dd></div>;
}

/** A command as it is typed into a terminal. One click marks all of it. */
export function Command({ children }: { children: string }): JSX.Element {
  return <code className="atlas-command">{children}</code>;
}

/** A path or code. A narrow column breaks it after "/" or "_" and not inside a word; copied, it is unchanged. */
export function Path({ children }: { children: string }): JSX.Element {
  return <code>{(children.match(/[^/_]+[/_]*|[/_]+/g) ?? []).map((part, index) => <Fragment key={index}>{index ? <wbr /> : null}{part}</Fragment>)}</code>;
}
