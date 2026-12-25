import { describeReason, type PaperAccount, type PaperRiskState } from "../../api/paperAccount";
import { beijingTime } from "../../utils/format";
import { t } from "../../i18n";

export interface KillSwitchView {
  label: string;
  tone: "success" | "warning" | "danger";
  detail: string;
}

/**
 * The kill switch as every surface shows it. Only explicit booleans are
 * measurements: a payload without them is unknown, never "standing by".
 */
export function killSwitchView(risk: PaperRiskState | undefined): KillSwitchView {
  if (typeof risk?.killSwitch?.active !== "boolean" || typeof risk.riskEngineAttached !== "boolean") {
    return { label: t("熔断未知"), tone: "warning", detail: t("读不到纸面账户，熔断状态未知。") };
  }
  const { killSwitch: kill } = risk;
  if (kill.active) {
    return {
      label: t("熔断已触发（{0}）", kill.scope === "PORTFOLIO" ? t("整个账户") : kill.scope ?? t("范围未知")),
      tone: "danger",
      detail: t("{0}，{1} 触发。{2}", kill.reason ?? t("没有记录原因"), beijingTime(kill.triggeredAt) ?? t("时间未记录"), kill.reduceOnly ? t("只能减仓：买入被拒，卖出放行。") : t("范围内的委托全部被拒。")),
    };
  }
  if (!risk.riskEngineAttached) return { label: t("熔断未接入"), tone: "danger", detail: t("风险引擎没有接入，回撤和亏损从不评估。") };
  return { label: t("熔断已就位，没有触发"), tone: "success", detail: t("风险引擎已接入，熔断没有触发。") };
}

export interface Blocker { text: string; next: string }

/** What keeps this account from trading or from being measured, worst first. */
export function accountBlockers(account: PaperAccount): Blocker[] {
  const risk = account.riskState;
  const found: Blocker[] = [];
  const add = (when: boolean | undefined, text: string, next: string): void => { if (when) found.push({ text, next }); };
  add(risk.killSwitch.active, t("熔断已触发：{0}", killSwitchView(risk).detail), t("核对原因后，用 quantagent paper-clear-kill-switch 人工解除。"));
  add(!risk.riskEngineAttached, t("风险引擎没有接入，不施加任何组合限额。"), t("检查 Quant API 的启动日志。"));
  add(risk.dailyLossHalt?.active, t("当日亏损超过上限，今天停止买入。"), t("下一个交易日自动恢复。"));
  add(risk.unpriceableSymbols.length > 0, t("无法估值：{0} 没有行情。", risk.unpriceableSymbols.join(t("、"))), t("补齐行情后重新读取。"));
  add(account.accountIdentity.reasons.accountInstanceId?.startsWith("identity_record_unreadable"), t("账户身份文件读不出来或校验失败。"), t("核对 {0}。", account.accountIdentity.identityPath));
  add(risk.industryLimit?.mode === "refuse_unmeasured", t("买入全部被拒：没有行业归属表，算不出一个行业占多少。"), t("用 scripts/run_quant_ui.sh 启动，它会自动带上行业归属表。"));
  add(!account.writable, t("账本只读：另一个进程持有写锁。"), t("确认是哪个进程在写，不要同时开两个。"));
  return found;
}

/** The producer's machine reason in words, or verbatim when it is a new one. */
export function reasonText(reason: string | null | undefined): string {
  return describeReason(reason) ?? reason ?? t("数据方没有给出原因");
}
