import type { HealthFinding } from "../../api/operations";
import { t } from "../../i18n";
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
            <Todo text={finding.todo} />
          </li>
        );
      })}
    </ul>
  );
}
