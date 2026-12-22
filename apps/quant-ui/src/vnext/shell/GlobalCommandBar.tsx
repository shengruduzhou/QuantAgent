import {
  ArrowsInLineHorizontal,
  CaretDown,
  CircleNotch,
  Gear,
  HardDrives,
  LockKey,
  MagnifyingGlass,
  ShieldCheck,
  ShieldWarning,
  SidebarSimple,
  UserCircle,
  WarningCircle,
  WifiHigh,
  WifiSlash,
} from "@phosphor-icons/react";
import type { PaperAccount } from "../../api/paperAccount";
import type { JobSummary } from "../../api/types";
import type { JobEventStreamState } from "../../hooks/useJobEvents";
import type { OperationsHealthView } from "../../hooks/useOperationsHealth";
import { PIPELINE } from "../operations/labels";
import type { WorkspaceTab } from "../workspace/types";
import type { WorkspaceTheme } from "../workspace/types";
import { ThemeSwitcher } from "./ThemeSwitcher";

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
  onToggleDensity,
  onSetTheme,
  openPath,
}: GlobalCommandBarProps): JSX.Element {
  const activeJobs = jobs.filter((job) => ["queued", "running", "cancelling"].includes(job.status)).length;
  const marketData = operations.health?.datasets.find((item) => item.id === "market_panel")?.coveredThrough;
  const contexts = Object.entries(activeTab.context).filter((entry): entry is [string, string] => Boolean(entry[1]));

  return (
    <header className="vnext-commandbar">
      <div className="vnext-brand-cluster">
        <button type="button" className="vnext-icon-button" onClick={onToggleRail} aria-label={railExpanded ? "收起模块栏" : "展开模块栏"}>
          <SidebarSimple size={19} weight="duotone" />
        </button>
        <button type="button" className="vnext-workspace-name" onClick={onOpenCommand}>
          <span>QUANTAGENT</span>
          <strong>{activeTab.title}</strong>
          <CaretDown size={12} />
        </button>
      </div>

      <button type="button" className="vnext-global-search" onClick={onOpenCommand} aria-label="打开全局实体与命令搜索">
        <MagnifyingGlass size={17} />
        <span>搜索股票、因子、模型、回测或命令</span>
        <kbd>⌘K</kbd>
      </button>

      <div className="vnext-context-strip" aria-label="当前工作区上下文">
        {contexts.slice(0, 3).map(([key, value]) => (
          <span key={key}><small>{key}</small><strong>{value}</strong></span>
        ))}
        <span title="日行情面板覆盖到的最后交易日"><small>行情截至</small><strong>{marketData ?? "未知"}</strong></span>
      </div>

      <div className="vnext-system-strip" aria-label="系统与安全状态">
        <PipelineChip view={operations} onOpen={() => openPath("/")} />
        <ConnectionChip apiState={apiState} realtime={realtime} />
        {activeJobs ? (
          <button type="button" className="vnext-status-button vnext-collapsible-chip" onClick={() => openPath("/settings?view=jobs")}>
            <HardDrives size={14} /> {activeJobs} 个任务运行中
          </button>
        ) : null}
        <LiveChip account={paperAccount} state={paperAccountState} />
        <KillSwitchChip account={paperAccount} state={paperAccountState} onOpen={() => openPath("/t-plus-one")} />
        <ThemeSwitcher theme={theme} onChange={onSetTheme} />
        <button type="button" className="vnext-icon-button" onClick={onToggleDensity} aria-label={`切换为${density === "compact" ? "舒适" : "紧凑"}密度`} title={`Density: ${density}`}>
          <ArrowsInLineHorizontal size={17} />
        </button>
        <button type="button" className="vnext-icon-button" onClick={() => openPath("/settings")} aria-label="打开系统设置"><Gear size={17} /></button>
        <button type="button" className="vnext-icon-button" onClick={() => openPath("/help")} aria-label="打开用户与帮助"><UserCircle size={18} /></button>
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
      {tone === "success" ? <ShieldCheck size={14} /> : tone === "neutral" ? <CircleNotch size={14} className="spin" /> : <WarningCircle size={14} />}
      流水线{label}{outage ? ` · 连续 ${outage.runs} 次` : ""}
    </button>
  );
}

function ConnectionChip({ apiState, realtime }: { apiState: "loading" | "ready" | "error"; realtime: JobEventStreamState }): JSX.Element {
  const live = realtime.status === "live";
  const state = apiState === "ready" ? (live ? "ready" : "warning") : apiState;
  const label = apiState === "error" ? "API 未连接" : apiState === "loading" ? "连接中" : live ? "已连接" : "实时事件断开";
  return (
    <span className={`vnext-status-chip vnext-collapsible-chip state-${state}`} title={`API ${apiState}；任务事件流 ${realtime.status}`}>
      {state === "ready" ? <WifiHigh size={14} /> : <WifiSlash size={14} />} {label}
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
    return <span className="vnext-status-chip state-warning vnext-safety-chip" title="读不到交易策略，实盘状态未知">{state === "loading" ? <CircleNotch size={14} className="spin" /> : <WarningCircle size={14} />} 实盘状态未知</span>;
  }
  return live
    ? <span className="vnext-status-chip state-error vnext-safety-chip" title={account?.mode?.banner}><WarningCircle size={14} /> 实盘可用</span>
    : <span className="vnext-status-chip state-ready vnext-safety-chip" title={account?.mode?.banner ?? "策略禁止实盘"}><LockKey size={14} /> 实盘已禁用</span>;
}

function KillSwitchChip({ account, state, onOpen }: { account?: PaperAccount; state: "loading" | "ready" | "error"; onOpen: () => void }): JSX.Element {
  const risk = account?.riskState;
  let label: string;
  let tone: "ready" | "warning" | "error";
  let title: string;
  // Only an explicit boolean is a measurement: a payload without
  // killSwitch.active (or riskEngineAttached) is unknown, never "armed".
  if (state !== "ready" || !risk || typeof risk.killSwitch?.active !== "boolean"
      || typeof risk.riskEngineAttached !== "boolean") {
    label = "熔断未知";
    tone = "warning";
    title = "读不到纸面账户，熔断状态未知";
  } else if (risk.killSwitch.active) {
    label = `熔断已触发 · ${risk.killSwitch.scope ?? "?"}`;
    tone = "error";
    title = `${risk.killSwitch.reason ?? "no reason recorded"}${risk.killSwitch.reduceOnly ? " (reduce-only)" : ""}`;
  } else if (!risk.riskEngineAttached) {
    label = "熔断未接入";
    tone = "error";
    title = risk.reasons.riskEngine ?? "no risk engine attached";
  } else {
    label = "熔断待命";
    tone = "ready";
    title = "风险引擎已接入，熔断未触发";
  }
  return (
    <button type="button" className={`vnext-status-chip vnext-status-button state-${tone} vnext-safety-chip`} onClick={onOpen} title={title}>
      {tone === "ready" ? <ShieldCheck size={14} /> : tone === "error" ? <ShieldWarning size={14} /> : <WarningCircle size={14} />} {label}
    </button>
  );
}
