import type { ReactNode } from "react";

/** One fact about the subject: label on the left, value and its caveat on the right. */
export function Fact({ label, children }: { label: string; children: ReactNode }): JSX.Element {
  return <div><dt>{label}</dt><dd>{children}</dd></div>;
}

/** A table that may be wider than its column. Focusable, because Safari cannot scroll it by keyboard otherwise. */
export function ScrollTable({ label, children }: { label: string; children: ReactNode }): JSX.Element {
  return (
    <div className="atlas-scroll-x" tabIndex={0} role="group" aria-label={label}>
      <table className="atlas-grid" aria-label={label}>{children}</table>
    </div>
  );
}
