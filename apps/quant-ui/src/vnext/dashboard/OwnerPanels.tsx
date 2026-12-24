import { useRegister } from "../../api/register";
import { useApi } from "../../hooks/useApi";
import type { GovernanceStatus } from "../governance/GovernancePage";
import { t } from "../../i18n";
import { Panel } from "./Panel";

/** Questions only the owner can answer. The page shows them; it does not take the answer. */
export function OpenDecisions(): JSX.Element {
  const register = useRegister();
  const open = register.data?.data.decisions?.open;
  return (
    <section className="atlas-surface" aria-labelledby="decisions-title">
      <header className="atlas-surface-header"><h2 id="decisions-title">{t("等你决定")}</h2>{open?.length ? <small>{t("{0} 项，在对话里答复", open.length)}</small> : null}</header>
      {open?.length ? (
        <ul className="ops-deadlines">
          {open.map((item) => (
            <li key={item.id}>
              <div><strong>{item.question}</strong><small>{t("{0} 提出", item.asked)}</small></div>
              <p>{item.why}</p>
            </li>
          ))}
        </ul>
      ) : (
        <p className="atlas-surface-body">{open ? t("目前没有等你决定的事。") : register.isPending ? t("正在读取。") : t("读不到待决事项。这不代表没有。")}</p>
      )}
    </section>
  );
}

function firstRead(status: GovernanceStatus | undefined, pending: boolean): string {
  if (pending) return t("正在读取。");
  const test = status?.blindTest; // the first page stays readable whatever the server answers
  const refusals = test?.status === "ready" ? test.firstRead.refusals : null;
  if (!refusals) return t("不知道还差哪些条件才能揭盲。");
  return refusals.length ? t("还不能揭盲，差 {0} 个条件。", refusals.length) : t("文件能证明的条件都已满足，等待人工裁决。");
}

export function BlindTestBrief(): JSX.Element {
  const status = useApi<GovernanceStatus>(["governance"], "/governance/status");
  const test = status.data?.data?.blindTest;
  const known = test?.status === "ready" ? test : null;
  return (
    <Panel id="blind" title={t("盲测")} link={["/governance", t("查看条件")]}>
      {known ? (
        <dl className="ops-figures" data-columns="2">
          <div><dt>{t("有效交易日")}</dt><dd>{known.validDays ?? t("未知")}{known.firstRead.requiredSessions ? ` / ${known.firstRead.requiredSessions}` : ""}</dd></div>
          <div><dt>{t("最近的有效日")}</dt><dd>{known.lastValidDate ?? t("未知")}</dd></div>
          <div><dt>{t("记录的哈希链")}</dt><dd><span className="ops-state" data-tone={known.ledgerChainValid ? "success" : "danger"}>{known.ledgerChainValid === null ? t("未知") : known.ledgerChainValid ? t("完整") : t("断开")}</span></dd></div>
          <div><dt>{t("提前读取业绩")}</dt><dd>{known.nonRoutineAccesses === null ? t("未知") : t("{0} 次", known.nonRoutineAccesses)}</dd></div>
        </dl>
      ) : null}
      <p className="ops-body">{firstRead(status.data?.data, status.isPending)}</p>
      <p className="ops-foot">{t("揭盲之前，任何页面都不显示候选策略的业绩。")}</p>
    </Panel>
  );
}
