import { useState } from "react";
import { useRegister, type Decision } from "../../api/register";
import { useApi } from "../../hooks/useApi";
import { firstReadLine, recordState, whyNotCounted, type GovernanceStatus } from "../governance/blindTest";
import { t } from "../../i18n";
import { beijingTime, chinaTime } from "../../utils/format";
import { Path } from "../workbench/parts";
import { Panel } from "./Panel";

/** What each answer does. A press copies the answer together with its question; it counts once it stands in the conversation. */
function Choices({ item: { question, choices = [], silence } }: { item: Decision }): JSX.Element {
  const [copied, setCopied] = useState<{ answer: string; done: boolean } | null>(null);
  const copy = async (answer: string): Promise<void> => {
    try {
      await navigator.clipboard.writeText(t("关于“{0}”，我的决定是：{1}", question, answer));
      setCopied({ answer, done: true });
    } catch {
      setCopied({ answer, done: false });
    }
  };
  return (
    <>
      <dl className="ops-choices">
        {choices.map(({ answer, effect, advised }) => (
          <div key={answer}><dt><button type="button" className="atlas-action" data-variant={advised ? "primary" : undefined} onClick={() => void copy(answer)}>{answer}</button>{advised ? <small>{t("建议")}</small> : null}</dt><dd>{effect}</dd></div>
        ))}
        {silence ? <div><dt>{t("不答复")}</dt><dd>{silence}</dd></div> : null}
      </dl>
      <p role="status">{!copied ? null : copied.done ? t("已复制“{0}”，粘贴到和 Claude 的对话里才算答复。", copied.answer) : t("浏览器不让复制。请在和 Claude 的对话里写明是哪个问题，以及“{0}”。", copied.answer)}</p>
    </>
  );
}

/** The day by which an answer is needed, or that it has passed. */
export function answerBy(day: string): { words: string; tone: "warning" | "danger" } {
  return (chinaTime(Date.now()) ?? "").slice(0, 10) > day ? { words: t("期限 {0} 已过", day), tone: "danger" } : { words: t("最迟 {0} 答复", day), tone: "warning" };
}

/** Questions only the owner can answer. The page shows them; an answer counts only in the conversation. */
export function OpenDecisions(): JSX.Element {
  const register = useRegister();
  const open = register.data?.data.decisions?.open;
  return (
    <section className="atlas-surface" id="decisions" aria-labelledby="decisions-title">
      <header className="atlas-surface-header"><h2 id="decisions-title">{t("等你决定")}</h2>{open?.length ? <small>{t("{0} 项。点一个答复就会复制，粘贴到和 Claude 的对话里", open.length)}</small> : null}</header>
      {open?.length ? (
        <ul className="ops-deadlines">
          {open.map((item) => {
            const due = item.neededBy ? answerBy(item.neededBy) : null;
            return (
            <li key={item.id}>
              <div><strong>{item.question}</strong>{due ? <span className="ops-state" data-tone={due.tone}>{due.words}</span> : null}<small>{t("{0} 提出", item.asked)}</small></div>
              <p>{item.why}</p>
              {item.files ? <details><summary>{t("{0} 个文件", item.files.length)}</summary><ul className="reason-list">{item.files.map((file) => <li key={file}><Path>{file}</Path></li>)}</ul></details> : null}
              <Choices item={item} />
            </li>
            );
          })}
        </ul>
      ) : (
        <p className="atlas-surface-body">{open ? t("目前没有等你决定的事。") : register.isPending ? t("正在读取。") : t("读不到待决事项。这不代表没有。")}</p>
      )}
    </section>
  );
}

export function BlindTestBrief(): JSX.Element {
  const status = useApi<GovernanceStatus>(["governance"], "/governance/status");
  const test = status.data?.data?.blindTest;
  const known = test?.status === "ready" ? test : null;
  const record = recordState(known?.ledgerChainValid);
  const missed = known ? whyNotCounted(known) : null;
  return (
    <Panel id="blind" title={t("盲测")} note={known?.recordedAt ? t("截至 {0}", beijingTime(known.recordedAt)?.slice(5)) : null} link={["/governance#first-read", t("查看条件")]}>
      {known ? (
        <dl className="ops-figures" data-columns="2">
          <div><dt>{t("窗口内的交易日")}</dt><dd>{known.firstRead.sessions ?? t("未知")}{known.firstRead.requiredSessions ? <small>{t("揭盲要求 {0}，按这个数算", known.firstRead.requiredSessions)}</small> : null}</dd></div>
          <div><dt>{t("流水线全部正常的日子")}</dt><dd>{known.validDays ?? t("未知")}{known.lastValidDate ? <small>{t("最近 {0}", known.lastValidDate)}</small> : null}</dd></div>
          <div><dt>{t("每日记录")}</dt><dd><span className="ops-state" data-tone={record.tone}>{record.label}</span></dd></div>
          <div><dt>{t("登记在案的提前揭盲")}</dt><dd>{known.nonRoutineAccesses === null ? t("未知") : t("{0} 次", known.nonRoutineAccesses)}</dd></div>
        </dl>
      ) : null}
      <p className="ops-body">{status.isPending ? t("正在读取。") : firstReadLine(known?.firstRead.conditions ?? [])}</p>
      {missed ? <p className="ops-body">{missed}</p> : null}
      <p className="ops-foot">{t("揭盲之前，任何页面都不显示候选策略的业绩。提前揭盲靠登记，0 次不能证明没人看过。")}</p>
    </Panel>
  );
}
