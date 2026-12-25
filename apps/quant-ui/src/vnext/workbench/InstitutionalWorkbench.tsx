import { ArrowRight, CheckCircle, Database, Info, WarningCircle, type Icon } from "@phosphor-icons/react";
import type { ReactNode } from "react";
import { useLocation } from "react-router-dom";
import { t } from "../../i18n";
import { moduleForVNextPath, vnextModuleGroups } from "../workspace/modules";

export interface WorkbenchMetric {
  label: string;
  value: string;
  detail?: string;
  /** The figure the page is about: first, and larger than the rest. */
  lead?: boolean;
}

/** Every page's head. The line above the title is the page's group in the module bar. */
export function WorkbenchHeader({ title, description, actions }: { title: string; description: string; actions?: ReactNode }): JSX.Element {
  const { group } = moduleForVNextPath(useLocation().pathname);
  return (
    <header className="iw-header">
      <div>
        <span>{vnextModuleGroups.find(({ id }) => id === group)?.label}</span>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      {actions ? <div className="iw-header-actions">{actions}</div> : null}
    </header>
  );
}

/** Only a figure can be struck out when its result is withdrawn; “未记录” is not one. */
const isFigure = (text: string): boolean => /\d/.test(text);

export function WorkbenchMetricStrip({ metrics }: { metrics: WorkbenchMetric[] }): JSX.Element {
  return (
    <section className="iw-metric-strip" aria-label={t("决策指标")}>
      {metrics.map(({ label, value, detail, lead }) => (
        <article className="iw-metric" data-lead={lead} key={label}>
          <span>{label}</span>
          <strong data-figure={isFigure(value)}>{value}</strong>
          {detail ? <small data-figure={isFigure(detail)}>{detail}</small> : null}
        </article>
      ))}
    </section>
  );
}

export function SegmentedTabs<T extends string>({
  items,
  active,
  onChange,
  label,
}: {
  items: Array<{ id: T; label: string; count?: number }>;
  active: T;
  onChange: (value: T) => void;
  label: string;
}): JSX.Element {
  return (
    <nav className="iw-segmented-tabs" aria-label={label}>
      {items.map((item) => (
        <button type="button" key={item.id} className={active === item.id ? "active" : ""} aria-pressed={active === item.id} onClick={() => onChange(item.id)}>
          {item.label}{item.count !== undefined ? <span>{item.count}</span> : null}
        </button>
      ))}
    </nav>
  );
}

/** Nothing to show: what is missing and what to do about it. */
export function ActionableState({ title, detail, icon: StateIcon = Database, tone, primary }: {
  title: string;
  detail: string;
  icon?: Icon;
  tone?: "warning";
  primary?: { label: string; onClick: () => void };
}): JSX.Element {
  return (
    <div className="iw-actionable-state" data-tone={tone}>
      <StateIcon size={25} weight="duotone" aria-hidden="true" />
      <div><strong>{title}</strong><p>{detail}</p></div>
      {primary ? <button type="button" className="atlas-action" data-variant="primary" onClick={primary.onClick}>{primary.label}<ArrowRight size={13} aria-hidden="true" /></button> : null}
    </div>
  );
}

const NOTICE = { info: Info, success: CheckCircle, warning: WarningCircle };

export function TruthNotice({ children, tone = "info" }: { children: ReactNode; tone?: keyof typeof NOTICE }): JSX.Element {
  const NoticeIcon = NOTICE[tone];
  return <div className="iw-truth-notice" data-tone={tone}><NoticeIcon size={15} weight="duotone" aria-hidden="true" /><span>{children}</span></div>;
}
