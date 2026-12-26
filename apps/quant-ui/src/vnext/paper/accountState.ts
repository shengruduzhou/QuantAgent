import { describeReason, type PaperAccount, type PaperRiskState } from "../../api/paperAccount";
import { beijingTime } from "../../utils/format";
import { gap, t } from "../../i18n";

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
  const { riskState: risk, progress } = account;
  const found: Blocker[] = [];
  const add = (when: boolean | undefined, text: string, next: string): void => { if (when) found.push({ text, next }); };
  add(risk.killSwitch.active, t("熔断已触发：{0}", killSwitchView(risk).detail), t("核对原因后先停掉网页服务，再运行 quantagent paper-clear-kill-switch --ledger {0} --confirm --author 你的名字 --reason \"至少 8 个字的理由\"，然后重新启动服务。", account.accountIdentity.identityPath.replace(/[^/]*$/, "operational.jsonl")));
  const { session, symbols = [], unread = [] } = progress.blocked ?? {};
  const unknown = symbols.filter((symbol) => !unread.includes(symbol));
  add(unread.length > 0, t("账户停在 {0} 之前：{1} 那天除权除息，还没有读过它的分红页面，分不清是现金还是新股，所以不成交也不估值。", session, unread.join(t("、"))), t("运行 scripts/u0_pit_intervals.py dividends --held --allow-network，账户在一分钟内接着处理。"));
  add(unknown.length > 0, t("账户停在 {0} 之前：查不到 {1} 那天有没有除权除息，所以不成交也不估值。", session, unknown.join(t("、"))), t("当天收盘后、24 点前运行 scripts/u0_eod_snapshot.py capture --allow-network。错过了，就在之后的日子运行 scripts/u0_pit_intervals.py factors --allow-network --max-minutes 300 --out-dir runtime/data/u0/pit_<日期>，再用 dividends 运行一次，见 docs/OPERATIONS.md §3。"));
  add(Boolean(progress.calendarError), t("不能下单：{0}", progress.calendarError), t("运行 scripts/u0_pit_intervals.py calendar --allow-network 更新交易日历。"));
  add(Boolean(progress.workerError), t("处理委托时出错：{0}", progress.workerError), t("服务每分钟再试一次。一直这样，就检查 Quant API 的日志。"));
  add(!risk.riskEngineAttached, t("风险引擎没有接入，不施加任何组合限额。"), t("检查 Quant API 的启动日志。"));
  add(risk.dailyLossHalt?.active, t("{0} 的亏损超过上限，那天停止了买入。", risk.dailyLossHalt?.session), t("只影响那一天，下一个交易日照常。"));
  add(Boolean(progress.delistingNoticesError), t("读不到公司的退市整理期公告：不接受买入，退市的持仓也先不核销。"), t("检查 runtime/data/u0/pit/_st_announcements/events.parquet。"));
  add(risk.unpriceableSymbols.length > 0, t("无法估值：{0} 没有行情。", risk.unpriceableSymbols.join(t("、"))), t("补齐行情后重新读取。"));
  add(account.accountIdentity.reasons.accountInstanceId?.startsWith("identity_record_unreadable"), t("账户身份文件读不出来或校验失败。"), t("核对 {0}。", account.accountIdentity.identityPath));
  add(risk.industryLimit?.mode === "refuse_unmeasured", t("买入全部被拒：没有行业归属表，算不出一个行业占多少。"), t("检查 runtime/data/u0/pit/industry_sw/ 里的表，重建的命令写在 scripts/u0_industry_sw.py 开头；设了 QUANTAGENT_PAPER_SECTOR_MAP 就检查它指的文件。"));
  add(!account.writable, t("账本只读：另一个进程持有写锁。"), t("确认是哪个进程在写，不要同时开两个。"));
  return found;
}

/** While something is held: up to which day the closing snapshots go and what has to be done next. */
export function evidenceLine({ progress: { evidence, closedSession } }: PaperAccount): string | null {
  if (!evidence) return null;
  const { session, booked, snapshot, unread, today, lastSnapshot, nextSnapshot } = evidence;
  const so = lastSnapshot ? t("收盘快照采到 {0}。", lastSnapshot) : t("还没有收盘快照。");
  if (!booked && !snapshot && !today) return so + gap + t("{0} 的错过了，纸面账户停在 {1}。", session, closedSession);
  if (!booked && unread.length) return so + gap + t("还要读 {0} 只持仓的分红页面，纸面账户才能过 {1}。", unread.length, session);
  return nextSnapshot ? so + gap + t("持有股票时每个交易日都要采：下一次是 {0} 收盘后、北京时间 24 点（日本时间次日 1 点）之前。", nextSnapshot) : so;
}

/** The producer's machine reason in words, or verbatim when it is a new one. */
export function reasonText(reason: string | null | undefined): string {
  return describeReason(reason) ?? reason ?? t("数据方没有给出原因");
}
