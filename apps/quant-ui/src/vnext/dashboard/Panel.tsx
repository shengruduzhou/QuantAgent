import { ArrowRight } from "@phosphor-icons/react";
import type { ReactNode } from "react";
import { Link } from "react-router-dom";

/** One block of the start page. `link` is [path, label of the page with the full story]. */
export function Panel({ id, title, note, link, rail, children }: { id: string; title: string; note?: ReactNode; link?: [string, string]; rail?: "warning" | "danger"; children: ReactNode }): JSX.Element {
  return (
    <section className="atlas-surface ops-panel" data-panel={id} data-rail={rail} aria-labelledby={`panel-${id}`}>
      <header className="atlas-surface-header">
        <h2 id={`panel-${id}`}>{title}</h2>
        {note ? <small>{note}</small> : null}
        {link ? <Link className="ops-link" to={link[0]}>{link[1]} <ArrowRight size={12} aria-hidden="true" /></Link> : null}
      </header>
      {children}
    </section>
  );
}
