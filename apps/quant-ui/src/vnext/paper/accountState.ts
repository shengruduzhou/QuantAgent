import { describeReason, type PaperAccount, type PaperRiskState } from "../../api/paperAccount";
import { chinaTime } from "../../utils/format";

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
    return { label: "熔断未知", tone: "warning", detail: "读不到纸面账户，熔断状态未知。" };
  }
  const { killSwitch: kill } = risk;
  if (kill.active) {
    return {
      label: `熔断已触发（${kill.scope === "PORTFOLIO" ? "整个账户" : kill.scope ?? "范围未知"}）`,
      tone: "danger",
      detail: `${kill.reason ?? "没有记录原因"}，${chinaTime(kill.triggeredAt) ?? "时间未记录"} 触发。${kill.reduceOnly ? "只能减仓：买入被拒，卖出放行。" : "范围内的委托全部被拒。"}`,
    };
  }
  if (!risk.riskEngineAttached) return { label: "熔断未接入", tone: "danger", detail: "风险引擎没有接入，回撤和亏损从不评估。" };
  return { label: "熔断待命", tone: "success", detail: "风险引擎已接入，熔断没有触发。" };
}

export interface Blocker { text: string; next: string }

/** What keeps this account from trading or from being measured, worst first. */
export function accountBlockers(account: PaperAccount): Blocker[] {
  const risk = account.riskState;
  const found: Blocker[] = [];
  const add = (when: boolean | undefined, text: string, next: string): void => { if (when) found.push({ text, next }); };
  add(risk.killSwitch.active, `熔断已触发：${killSwitchView(risk).detail}`, "核对原因后，用 quantagent paper-clear-kill-switch 人工解除。");
  add(!risk.riskEngineAttached, "风险引擎没有接入，不施加任何组合限额。", "检查 Quant API 的启动日志。");
  add(risk.dailyLossHalt?.active, "当日亏损超过上限，今天停止买入。", "下一个交易日自动恢复。");
  add(risk.unpriceableSymbols.length > 0, `无法估值：${risk.unpriceableSymbols.join("、")} 没有行情。`, "补齐行情后重新读取。");
  add(account.accountIdentity.reasons.accountInstanceId?.startsWith("identity_record_unreadable"), "账户身份文件读不出来或校验失败。", `核对 ${account.accountIdentity.identityPath}。`);
  add(risk.industryLimit?.mode === "refuse_unmeasured", "买入全部被拒：没有行业映射，行业集中度无法测量。", "把行业映射文件写入 QUANTAGENT_PAPER_SECTOR_MAP，再重启 Quant API。");
  add(!account.writable, "账本只读：另一个进程持有写锁。", "确认是哪个进程在写，不要同时开两个。");
  return found;
}

/** The producer's machine reason in words, or verbatim when it is a new one. */
export function reasonText(reason: string | null | undefined): string {
  return describeReason(reason) ?? reason ?? "数据方没有给出原因";
}
