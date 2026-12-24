import { ArrowRight } from "@phosphor-icons/react";
import { Link } from "react-router-dom";
import { useRegister } from "../../api/register";
import { useApi } from "../../hooks/useApi";
import type { GovernanceStatus } from "../governance/GovernancePage";
import { t, tx } from "../../i18n";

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
  return (
    <section className="atlas-surface" aria-labelledby="blind-brief-title">
      <header className="atlas-surface-header"><h2 id="blind-brief-title">{t("盲测")}</h2></header>
      <div className="ops-research">
        <p>{firstRead(status.data?.data, status.isPending)}</p>
        <Link className="ops-link" to="/governance">{tx("查看条件 {0}", <ArrowRight size={12} aria-hidden="true" />)}</Link>
      </div>
    </section>
  );
}
