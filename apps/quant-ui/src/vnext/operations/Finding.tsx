import { Link } from "react-router-dom";
import type { HealthFinding } from "../../api/operations";
import { useRegister } from "../../api/register";
import { t, tx } from "../../i18n";
import { StateIcon } from "./StateIcon";

/** "Since when, how many trading days": the sentence nobody could read before. */
export function sinceLine({ since, sessions }: { since: string; sessions: number | null }): string {
  return sessions === null ? t("从 {0} 起有记录", since) : t("从 {0} 起有记录，共 {1} 个交易日", since, sessions);
}

/** "需要处理：…", with the part that matters at first sight in bold. */
export function Todo({ text }: { text: string | null }): JSX.Element | null {
  const [, short, more] = /^(.*?[：:。.])(.*)$/.exec(text ?? "") ?? [null, text, ""];
  return short ? <p><strong>{short}</strong>{more}</p> : null;
}

/** The question to the owner that would settle a finding, as the register has it: one place says how far its cure has come. */
export function Asked({ finding: { id }, show }: { finding: HealthFinding; show?: (panel: string) => void }): JSX.Element | null {
  const asked = useRegister().data?.data.decisions?.open.find(({ settles }) => settles === id);
  return asked ? <p>{tx("这一项等你答复：{0}", <Link className="ops-link" to={`/#decision-${asked.id}`} onClick={() => show?.("decisions")}>{asked.question}</Link>)}</p> : null;
}

/** The block of the data page that names the stocks behind "5 stocks miss 240 days". */
export const MISSING_STOCKS = "missing-stocks";

/** Whether a finding counts stocks with missing days, whose names that block has. */
export const countsStocks = ({ id, details }: HealthFinding): boolean => id === "panel_integrity" && details.some(({ raw }) => /INTERIOR_HOLES|STOPPED_WITHOUT/.test(raw));

export const NamesLink = (): JSX.Element => <Link className="ops-link" to={`/runtime?view=data&dataset=market_panel#${MISSING_STOCKS}`}>{t("看是哪几只股票、缺哪几天")}</Link>;

/** The checks of the daily healthcheck that did not pass: since when, what was found, and what the reader has to do. */
export function Findings({ findings }: { findings: HealthFinding[] }): JSX.Element {
  return (
    <ul>
      {findings.map((finding) => {
        const tone = finding.state === "failed" ? "danger" : "warning";
        return (
          <li key={finding.id}>
            <h4><span className="ops-state" data-tone={tone}><StateIcon tone={tone} />{finding.label}</span> <small>{sinceLine(finding)}</small></h4>
            <ul>{finding.details.map((detail) => <li key={detail.text} title={detail.raw}>{detail.text}</li>)}</ul>
            {countsStocks(finding) ? <p><NamesLink /></p> : null}
            <Todo text={finding.todo} />
            <Asked finding={finding} />
          </li>
        );
      })}
    </ul>
  );
}
