import type { ReactNode } from "react";

/** One fact about the subject: label on the left, value and its caveat on the right. */
export function Fact({ label, children }: { label: string; children: ReactNode }): JSX.Element {
  return <div><dt>{label}</dt><dd>{children}</dd></div>;
}
