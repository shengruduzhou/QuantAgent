import type { Icon } from "@phosphor-icons/react";
import {
  Atom,
  Brain,
  ChartLine,
  ChartLineUp,
  Database,
  Fire,
  Flask,
  Gauge,
  Gavel,
  Gear,
  HardDrives,
  Question,
  ShieldCheck,
  ShieldStar,
  Sparkle,
  Strategy,
  Wallet,
} from "@phosphor-icons/react";

export type VNextModuleGroup = "research" | "trading" | "control";

export interface VNextModule {
  id: string;
  path: string;
  label: string;
  caption: string;
  group: VNextModuleGroup;
  icon: Icon;
  keywords: string;
}

export const vnextModuleGroups: Array<{ id: VNextModuleGroup; label: string }> = [
  { id: "research", label: "研究" },
  { id: "trading", label: "交易" },
  { id: "control", label: "控制" },
];

export const vnextModules: VNextModule[] = [
  { id: "dashboard", path: "/", label: "今日总览", caption: "流水线与数据状态", group: "research", icon: ChartLineUp, keywords: "dashboard overview health pipeline 总览 健康 流水线 数据 截止" },
  { id: "market-intelligence", path: "/market-intelligence", label: "市场情报", caption: "热度 行业 财务 基金", group: "research", icon: Fire, keywords: "market fuyao hot stock dragon tiger industry concept financial fund etf reits 行情 热榜 龙虎榜 行业 概念 财务 基金" },
  { id: "factor", path: "/factors", label: "因子实验室", caption: "因子评估与审核", group: "research", icon: Atom, keywords: "factor alpha ic 因子" },
  { id: "fusion", path: "/fusion", label: "因子融合", caption: "组合方案搜索", group: "research", icon: Sparkle, keywords: "fusion blend pareto frontier robustness pbo dsr spa 融合 前沿 稳健" },
  { id: "strategy-studio", path: "/strategy", label: "策略实验室", caption: "编写与提交", group: "research", icon: Strategy, keywords: "strategy authoring factor model portfolio backtest risk 策略 编写 回测 风控" },
  { id: "runs", path: "/runs", label: "研究运行", caption: "结论与诊断", group: "research", icon: Gauge, keywords: "run job conclusion gate diagnosis retry 运行 结论 诊断 重试 闸门" },
  { id: "training", path: "/training", label: "训练实验室", caption: "训练实验", group: "research", icon: HardDrives, keywords: "training experiment run gpu checkpoint 训练" },
  { id: "model", path: "/models", label: "模型注册表", caption: "模型证据", group: "research", icon: Brain, keywords: "model registry prediction 模型" },
  { id: "backtest", path: "/backtests", label: "回测工作站", caption: "结果与对比", group: "research", icon: Flask, keywords: "backtest strategy experiment report 回测 报告" },
  { id: "chart", path: "/stock-replay", label: "个股图表", caption: "K 线与复盘", group: "trading", icon: ChartLine, keywords: "market chart kline replay stock k线 行情 个股" },
  { id: "t1", path: "/t-plus-one", label: "纸面执行", caption: "账户与执行证据", group: "trading", icon: Wallet, keywords: "paper t+1 account execution position trading 纸面 账户 执行 持仓" },
  { id: "council", path: "/council", label: "决策议事会", caption: "复核与否决", group: "control", icon: Gavel, keywords: "council agent veto override audit evidence 议事会 否决 推翻 审计" },
  { id: "risk", path: "/risk", label: "风险管理", caption: "限额与熔断", group: "control", icon: ShieldCheck, keywords: "risk gate kill switch exposure 风控 熔断 限额" },
  { id: "runtime", path: "/runtime", label: "数据与产物", caption: "数据 产物 血缘 清理", group: "control", icon: Database, keywords: "runtime artifact catalog cleanup data dataset provider coverage quarantine lineage pipeline 数据 产物 血缘 清理" },
  { id: "governance", path: "/governance", label: "运营治理", caption: "闸门与就绪度", group: "control", icon: ShieldStar, keywords: "governance shadow lineage readiness operations 治理 影子 就绪" },
  { id: "settings", path: "/settings", label: "任务与设置", caption: "任务 连接", group: "control", icon: Gear, keywords: "jobs task logs settings system connection 任务 设置 连接" },
  { id: "help", path: "/help", label: "帮助中心", caption: "使用说明", group: "control", icon: Question, keywords: "help keyboard guide 帮助" },
];

/** Removed pages and the page that took over; saved tabs and old links use it. */
const RETIRED_PATHS: Record<string, string> = {
  "/fuyao-research": "/market-intelligence",
  "/market-playbooks": "/market-intelligence",
  "/fund-research": "/market-intelligence?view=funds",
  "/selection": "/backtests",
  "/reports": "/backtests",
  "/parity": "/help",
};

export function currentPath(path: string): string {
  return RETIRED_PATHS[new URL(path, window.location.origin).pathname] ?? path;
}

export function moduleForVNextPath(path: string): VNextModule {
  const { pathname } = new URL(path, window.location.origin);
  return vnextModules.find((module) => module.path === pathname) ?? vnextModules[0];
}

export function contextForPath(path: string) {
  const url = new URL(path, window.location.origin);
  const read = (key: string): string | undefined => url.searchParams.get(key) ?? undefined;
  return {
    symbol: read("symbol"),
    experiment: read("experiment"),
    run: read("run") ?? read("runId"),
    model: read("model") ?? read("modelId"),
    portfolio: read("portfolio"),
    account: read("account"),
    artifact: read("artifact") ?? read("query"),
  };
}
