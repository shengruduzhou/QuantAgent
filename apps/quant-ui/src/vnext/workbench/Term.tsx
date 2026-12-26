import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { t } from "../../i18n";

/** The entries of the help page that other pages lead to. */
export type TermId = "rank-ic" | "icir" | "dsr" | "pbo" | "spa";

/** An abbreviation, with the way to what it means. */
export function Term({ id, children }: { id: TermId; children: ReactNode }): JSX.Element {
  return <Link className="atlas-term" to={`/help#${id}`} title={t("打开它的解释")}>{children}</Link>;
}
