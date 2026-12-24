import {
  ArrowsInLineHorizontal,
  CaretDown,
  CircleNotch,
  HardDrives,
  LockKey,
  MagnifyingGlass,
  Question,
  ShieldCheck,
  ShieldWarning,
  SidebarSimple,
  WarningCircle,
  WifiHigh,
  WifiSlash,
} from "@phosphor-icons/react";
import type { PaperAccount } from "../../api/paperAccount";
import type { JobSummary } from "../../api/types";
import type { JobEventStreamState } from "../../hooks/useJobEvents";
import type { OperationsHealthView } from "../../hooks/useOperationsHealth";
import { PIPELINE } from "../operations/labels";
import { killSwitchView } from "../paper/accountState";
import type { WorkspaceTab, WorkspaceTheme } from "../workspace/types";
import { SEARCH_PROMPT } from "./EntityCommandPalette";
import { Feedback } from "./Feedback";
import { LanguageSwitcher } from "./LanguageSwitcher";
import { ThemeSwitcher } from "./ThemeSwitcher";
import { t, tx } from "../../i18n";

const PALETTE_KEY = /Mac|iPhone|iPad/.test(navigator.platform) ? "⌘ K" : "Ctrl K";

interface GlobalCommandBarProps {
  activeTab: WorkspaceTab;
  operations: OperationsHealthView;
  apiState: "loading" | "ready" | "error";
  /** `/api/paper/account`; undefined while loading or when it failed. */
  paperAccount?: PaperAccount;
  paperAccountState: "loading" | "ready" | "error";
  jobs: JobSummary[];
  realtime: JobEventStreamState;
  railExpanded: boolean;
  density: "compact" | "comfortable";
  theme: WorkspaceTheme;
  onToggleRail: () => void;
  onOpenCommand: () => void;
  onOpenTasks: () => void;
  onToggleDensity: () => void;
  onSetTheme: (theme: WorkspaceTheme) => void;
  openPath: (path: string) => void;
}

export function GlobalCommandBar({
  activeTab,
  operations,
  apiState,
  paperAccount,
  paperAccountState,
  jobs,
  realtime,
  railExpanded,
  density,
  theme,
  onToggleRail,
  onOpenCommand,
  onOpenTasks,
  onToggleDensity,
  onSetTheme,
  openPath,
}: GlobalCommandBarProps): JSX.Element {
  const activeJobs = jobs.filter((job) => ["queued", "running", "cancelling"].includes(job.status)).length;
  const marketData = operations.health?.datasets.find((item) => item.id === "market_panel")?.coveredThrough;

  return (
    <header className="vnext-commandbar">
      <div className="vnext-brand-cluster">
        <button type="button" className="vnext-icon-button" onClick={onToggleRail} aria-label={railExpanded ? t("收起模块栏") : t("展开模块栏")}>
          <SidebarSimple size={19} weight="duotone" />
        </button>
        <button type="button" className="vnext-workspace-name" onClick={onOpenCommand}>
          <span>QUANTAGENT</span>
          <strong>{activeTab.title}</strong>
          <CaretDown size={12} />
        </button>
      </div>

      <button type="button" className="vnext-global-search" onClick={onOpenCommand}>
        <MagnifyingGlass size={17} aria-hidden="true" />
        <span>{SEARCH_PROMPT}</span>
        <kbd>{PALETTE_KEY}</kbd>
      </button>

      <div className="vnext-market-date" title={t("日行情面板覆盖到的最后交易日")}><small>{t("行情截至")}</small><strong>{marketData ?? t("未知")}</strong></div>

      <div className="vnext-system-strip" aria-label={t("系统与安全状态")}>
        <PipelineChip view={operations} onOpen={() => openPath("/")} />
        <ConnectionChip apiState={apiState} realtime={realtime} />
        {activeJobs ? (
          <button type="button" className="vnext-status-button vnext-collapsible-chip" onClick={onOpenTasks}>
            {tx("{0} {1} 个任务运行中", <HardDrives size={14} />, activeJobs)}</button>
        ) : null}
        <LiveChip account={paperAccount} state={paperAccountState} />
        <KillSwitchChip account={paperAccount} state={paperAccountState} onOpen={() => openPath("/paper")} />
        <Feedback page={activeTab.path} />
        <LanguageSwitcher />
        <ThemeSwitcher theme={theme} onChange={onSetTheme} />
        <button type="button" className="vnext-icon-button vnext-density" onClick={onToggleDensity} aria-label={t("切换为{0}密度", density === "compact" ? t("舒适") : t("紧凑"))} title={density === "compact" ? t("当前为紧凑密度") : t("当前为舒适密度")}>
          <ArrowsInLineHorizontal size={17} />
        </button>
        <button type="button" className="vnext-icon-button" onClick={() => openPath("/help")} aria-label={t("打开帮助中心")} title={t("帮助中心")}><Question size={18} /></button>
      </div>
    </header>
  );
}

const CHIP_STATE = { success: "ready", warning: "warning", danger: "error", neutral: "loading" } as const;

/** The daily pipeline's state follows the operator onto every page. */
function PipelineChip({ view, onOpen }: { view: OperationsHealthView; onOpen: () => void }): JSX.Element {
  const { label, tone } = PIPELINE[view.status];
  const outage = view.health?.pipeline.outage;
  return (
    <button type="button" className={`vnext-status-chip vnext-status-button state-${CHIP_STATE[tone]} vnext-safety-chip`} onClick={onOpen} title={view.error ?? view.health?.pipeline.reason}>
      {tx("{0}流水线{1}{2}", tone === "success" ? <ShieldCheck size={14} /> : tone === "neutral" ? <CircleNotch size={14} className="spin" /> : <WarningCircle size={14} />, label, outage ? t(" · 连续 {0} 次", outage.runs) : "")}
    </button>
  );
}

function ConnectionChip({ apiState, realtime }: { apiState: "loading" | "ready" | "error"; realtime: JobEventStreamState }): JSX.Element {
  const live = realtime.status === "live";
  const state = apiState === "ready" ? (live ? "ready" : "warning") : apiState;
  const label = apiState === "error" ? t("API 未连接") : apiState === "loading" ? t("连接中") : live ? t("已连接") : t("实时事件断开");
  return (
    <span className={`vnext-status-chip vnext-collapsible-chip state-${state}`} title={t("API {0}；任务事件流 {1}", apiState, realtime.status)}>
      {state === "ready" ? <WifiHigh size={14} /> : <WifiSlash size={14} />} <span className="chip-words">{label}</span>
    </span>
  );
}

/**
 * Both safety chips are read from `/api/paper/account`. They used to be one
 * string literal, "KILL LOCKED", painted green whatever the venue said — so a
 * tripped (or never-attached) kill switch read exactly like a healthy one.
 */
function LiveChip({ account, state }: { account?: PaperAccount; state: "loading" | "ready" | "error" }): JSX.Element {
  const live = account?.mode?.live_trading_available;
  if (state !== "ready" || live === undefined) {
    return <span className="vnext-status-chip state-warning vnext-safety-chip" title={t("读不到交易策略，实盘状态未知")}>{tx("{0} 实盘状态未知", state === "loading" ? <CircleNotch size={14} className="spin" /> : <WarningCircle size={14} />)}</span>;
  }
  return live
    ? <span className="vnext-status-chip state-error vnext-safety-chip" title={account?.mode?.banner}>{tx("{0} 实盘可用", <WarningCircle size={14} />)}</span>
    : <span className="vnext-status-chip state-ready vnext-safety-chip" title={account?.mode?.banner ?? t("策略禁止实盘")}><LockKey size={14} /> <span className="chip-words">{t("实盘已禁用")}</span></span>;
}

function KillSwitchChip({ account, state, onOpen }: { account?: PaperAccount; state: "loading" | "ready" | "error"; onOpen: () => void }): JSX.Element {
  const { label, tone, detail } = killSwitchView(state === "ready" ? account?.riskState : undefined);
  return (
    <button type="button" className={`vnext-status-chip vnext-status-button state-${CHIP_STATE[tone]} vnext-safety-chip`} onClick={onOpen} title={detail}>
      {tone === "success" ? <ShieldCheck size={14} /> : tone === "danger" ? <ShieldWarning size={14} /> : <WarningCircle size={14} />} <span className="chip-words">{label}</span>
    </button>
  );
}
