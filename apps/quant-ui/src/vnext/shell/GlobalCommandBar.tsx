import {
  CircleNotch,
  HardDrives,
  LockKey,
  MagnifyingGlass,
  Question,
  ShieldCheck,
  ShieldWarning,
  SidebarSimple,
  WarningCircle,
  XCircle,
  WifiHigh,
  WifiSlash,
} from "@phosphor-icons/react";
import type { PaperAccount } from "../../api/paperAccount";
import type { JobSummary } from "../../api/types";
import type { JobEventStreamState } from "../../hooks/useJobEvents";
import type { OperationsHealthView } from "../../hooks/useOperationsHealth";
import { PIPELINE } from "../operations/labels";
import { priceSources } from "../operations/prices";
import { killSwitchView } from "../paper/accountState";
import type { WorkspaceDensity, WorkspaceTab, WorkspaceTheme } from "../workspace/types";
import { SEARCH_PROMPT } from "./EntityCommandPalette";
import { DisplayMenu } from "./DisplayMenu";
import { Feedback } from "./Feedback";
import { LanguageSwitcher } from "./LanguageSwitcher";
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
  density: WorkspaceDensity;
  theme: WorkspaceTheme;
  onToggleRail: () => void;
  onOpenCommand: () => void;
  onOpenTasks: () => void;
  setDensity: (density: WorkspaceDensity) => void;
  setTheme: (theme: WorkspaceTheme) => void;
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
  setDensity,
  setTheme,
  openPath,
}: GlobalCommandBarProps): JSX.Element {
  const activeJobs = jobs.filter((job) => ["queued", "running", "cancelling"].includes(job.status)).length;
  const prices = operations.health?.prices;

  return (
    <header className="vnext-commandbar">
      <div className="vnext-brand-cluster">
        <button type="button" className="vnext-icon-button" onClick={onToggleRail} aria-expanded={railExpanded} aria-label={railExpanded ? t("收起模块栏") : t("展开模块栏")}>
          <SidebarSimple size={19} weight="duotone" />
        </button>
        <strong className="vnext-page-name">{activeTab.title}</strong>
      </div>

      <button type="button" className="vnext-global-search" onClick={onOpenCommand}>
        <MagnifyingGlass size={17} aria-hidden="true" />
        <span>{SEARCH_PROMPT}</span>
        <kbd>{PALETTE_KEY}</kbd>
      </button>

      <button type="button" className="vnext-market-date" onClick={() => openPath("/runtime")} title={prices ? priceSources(prices).join("\n") : undefined}><small>{t("行情截至")}</small> <strong>{prices?.through ?? t("未知")}</strong></button>

      <div className="vnext-system-strip" aria-label={t("系统与安全状态")}>
        <PipelineChip view={operations} onOpen={() => openPath("/")} />
        <ConnectionChip apiState={apiState} realtime={realtime} />
        {activeJobs ? (
          <button type="button" className="vnext-status-button vnext-collapsible-chip" onClick={onOpenTasks}>
            {tx("{0} {1} 个任务运行中", <HardDrives size={14} />, activeJobs)}</button>
        ) : null}
        <LiveChip account={paperAccount} state={paperAccountState} onOpen={() => openPath("/governance")} />
        <KillSwitchChip account={paperAccount} state={paperAccountState} onOpen={() => openPath("/paper")} />
        <Feedback page={activeTab.path} />
        <LanguageSwitcher />
        <DisplayMenu theme={theme} density={density} setTheme={setTheme} setDensity={setDensity} />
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
      {tx("{0}流水线{1}{2}", tone === "success" ? <ShieldCheck size={14} /> : tone === "neutral" ? <CircleNotch size={14} className="spin" /> : tone === "danger" ? <XCircle size={14} /> : <WarningCircle size={14} />, label, outage?.sessions ? <span className="chip-more">{t(" · 已 {0} 个交易日", outage.sessions)}</span> : "")}
    </button>
  );
}

function ConnectionChip({ apiState, realtime }: { apiState: "loading" | "ready" | "error"; realtime: JobEventStreamState }): JSX.Element {
  const live = realtime.status === "live";
  const state = apiState === "ready" ? (live ? "ready" : "warning") : apiState;
  const label = apiState === "error" ? t("API 未连接") : apiState === "loading" ? t("连接中") : live ? t("已连接") : t("实时事件断开");
  return (
    <span className={`vnext-status-chip vnext-collapsible-chip state-${state}`} title={state === "ready" ? t("接口正常；任务状态实时更新") : apiState === "ready" ? t("接口正常；任务状态没有实时更新") : label}>
      {state === "ready" ? <WifiHigh size={14} /> : <WifiSlash size={14} />} <span className="chip-words">{label}</span>
    </span>
  );
}

/**
 * Both safety chips are read from `/api/paper/account`. They used to be one
 * string literal, "KILL LOCKED", painted green whatever the venue said — so a
 * tripped (or never-attached) kill switch read exactly like a healthy one.
 */
function LiveChip({ account, state, onOpen }: { account?: PaperAccount; state: "loading" | "ready" | "error"; onOpen: () => void }): JSX.Element {
  const live = account?.mode?.live_trading_available;
  if (state !== "ready" || live === undefined) {
    return <span className="vnext-status-chip state-warning vnext-safety-chip" title={t("读不到交易策略，实盘状态未知")}>{tx("{0} 实盘状态未知", state === "loading" ? <CircleNotch size={14} className="spin" /> : <WarningCircle size={14} />)}</span>;
  }
  return live
    ? <span className="vnext-status-chip state-error vnext-safety-chip">{tx("{0} 实盘可用", <WarningCircle size={14} />)}</span>
    : <button type="button" className="vnext-status-chip vnext-status-button state-ready vnext-safety-chip" onClick={onOpen} title={t("这个版本没有实盘功能。点开看实盘之前还缺什么")}><LockKey size={14} /> <span className="chip-constant">{t("实盘已禁用")}</span></button>;
}

function KillSwitchChip({ account, state, onOpen }: { account?: PaperAccount; state: "loading" | "ready" | "error"; onOpen: () => void }): JSX.Element {
  const { label, tone, detail } = killSwitchView(state === "ready" ? account?.riskState : undefined);
  return (
    <button type="button" className={`vnext-status-chip vnext-status-button state-${CHIP_STATE[tone]} vnext-safety-chip`} onClick={onOpen} title={detail}>
      {tone === "success" ? <ShieldCheck size={14} /> : tone === "danger" ? <ShieldWarning size={14} /> : <WarningCircle size={14} />} <span className="chip-words">{label}</span>
    </button>
  );
}
