import { Link } from "react-router-dom";
import { useMachineLoad } from "../../api/dashboard";
import { latestMeasured, useRegister } from "../../api/register";
import type { BacktestSummary } from "../../api/types";
import { untilIndexed, useApi } from "../../hooks/useApi";
import type { OperationsHealthView } from "../../hooks/useOperationsHealth";
import { usePaperAccount } from "../../hooks/usePaperAccount";
import { gap, t } from "../../i18n";
import { formatBytes, formatNumber } from "../../utils/format";
import type { GovernanceStatus } from "../governance/blindTest";
import { DATASET, type Tone } from "../operations/labels";
import { evidenceDue } from "../paper/accountState";
import { QUESTION } from "../runs/ResearchQuestions";
import { doNotQuoteAlone } from "../factors/judged";
import { MODEL, useModelResult } from "../factors/modelState";
import { points } from "./GoalInterval";
import { answerBy } from "./OwnerPanels";

interface Tile { label: string; value: string | null; note: string; tone?: Tone; to: string; /** 0 to 1 */ progress?: number }

const UNKNOWN = t("未知");

/** Six numbers to start the day with. A number nobody measured reads 未知, never 0. `show` brings back a panel the reader has hidden. */
export function KpiRow({ operations, show }: { operations: OperationsHealthView; show: (panel: string) => void }): JSX.Element {
  const governance = useApi<GovernanceStatus>(["governance"], "/governance/status").data?.data?.blindTest;
  const register = useRegister().data?.data;
  const paper = usePaperAccount();
  const account = paper.isError ? undefined : paper.data?.data;
  const load = useMachineLoad().data?.data;
  const { through = null, panel: priced = null } = operations.health?.prices ?? {};
  const panel = operations.health?.datasets.find((item) => item.id === "market_panel");
  const behind = panel?.sessionsBehind ? t("落后 {0} 个交易日", panel.sessionsBehind) : null;
  const blind = governance?.status === "ready" ? governance : null;
  const { requiredSessions: needed = null, sessions = null } = blind?.firstRead ?? {};
  const measured = latestMeasured(register);
  const record = useApi<BacktestSummary[]>(["backtests"], "/backtests", undefined, untilIndexed).data?.data?.find(({ id }) => id === measured?.backtestId);
  const hybrid = useModelResult().data?.data;
  // The figure says whose it is before anything else: the study and the years of its backtest.
  const study = measured?.title ?? measured?.question ?? "";
  const who = record?.startDate && record.endDate ? t("{0}，{1}–{2} 年回测", study, record.startDate.slice(0, 4), record.endDate.slice(0, 4)) : t("{0}，回测", study);
  const warning = measured?.id === MODEL && hybrid?.state === "published" ? doNotQuoteAlone(hybrid) : null;
  const interval = measured?.excess ? [QUESTION[measured.status].label, points(measured.excess.low), points(measured.excess.high)] : null;
  const open = register?.decisions?.open.length ?? null;
  const first = register?.decisions?.open[0]?.neededBy;
  const nav = account?.riskState?.nav ?? null;
  const due = account && evidenceDue(account);
  const gpu = load?.gpus?.[0];
  const tiles: Tile[] = [
    { label: t("行情截至"), value: through, note: !panel || !priced ? UNKNOWN : through !== priced ? t("来自收盘快照；日线主表到 {0}", priced) : behind ?? DATASET[panel.status].label, tone: panel ? DATASET[panel.status].tone : "warning", to: "/runtime" },
    { label: t("盲测窗口交易日"), value: sessions === null ? null : needed ? `${sessions} / ${needed}` : String(sessions), note: sessions !== null && needed && sessions >= needed ? t("天数够了，还有别的条件") : needed ? t("满 {0} 天才能揭盲", needed) : UNKNOWN, progress: sessions !== null && needed ? sessions / needed : undefined, to: "/governance#first-read" },
    { label: t("比等权多（百分点/年）"), value: measured?.excess ? points(measured.excess.point) : null, note: !interval ? UNKNOWN : [t("{0}：{1}。95% 区间 {2} 至 {3}。", who, ...interval), warning ?? "", measured?.status === "passed" && measured.limits?.length ? t("有限制：{0}", measured.limits[0]) : "", measured?.later ? t("审计估计（不是检验）：以后更可能每年比对照多 {0} 至 {1} 个百分点。", measured.later.low, measured.later.high) : ""].filter(Boolean).join(gap), tone: "warning", to: measured?.backtestId ? `/backtests?run=${measured.backtestId}` : "/runs" },
    { label: t("纸面账户净值（元）"), value: nav === null ? null : formatNumber(nav, 0), note: account ? [t("持仓 {0} 只", Object.keys(account.positions ?? {}).length), due?.words].filter(Boolean).join(t("；")) : UNKNOWN, tone: due?.tone, to: "/paper" },
    { label: t("等你决定"), value: open === null ? null : t("{0} 项", open), note: open === null ? UNKNOWN : first ? answerBy(first).words : open ? t("在对话里答复") : t("没有待办"), tone: first ? answerBy(first).tone : open ? "warning" : undefined, to: "/#decisions" },
    { label: t("可用磁盘"), value: load?.diskFreeBytes == null ? null : formatBytes(load.diskFreeBytes), note: gpu ? t("显卡负载 {0}%", formatNumber(gpu.utilizationPercent, 0)) : t("没有读到显卡"), progress: load?.diskFreeBytes != null && load.diskTotalBytes ? 1 - load.diskFreeBytes / load.diskTotalBytes : undefined, to: "/runtime?view=cleanup" },
  ];
  return (
    <ul className="ops-kpis" aria-label={t("今天的六个数字")}>
      {tiles.map((tile) => (
        <li key={tile.label}>
          <Link to={tile.to} onClick={tile.to.startsWith("/#") ? () => show(tile.to.slice(2)) : undefined}>
            <span>{tile.label}</span>
            <strong data-unknown={tile.value === null || undefined}>{tile.value ?? UNKNOWN}</strong>
            {tile.progress === undefined ? null : <i className="ops-meter" aria-hidden="true"><i style={{ width: `${Math.min(tile.progress, 1) * 100}%` }} /></i>}
            <small data-tone={tile.tone}>{tile.note}</small>
          </Link>
        </li>
      ))}
    </ul>
  );
}
