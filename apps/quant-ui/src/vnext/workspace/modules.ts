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
  Question,
  ShieldStar,
  Sparkle,
  Strategy,
  Wallet,
} from "@phosphor-icons/react";
import { t } from "../../i18n";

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
  { id: "research", label: t("研究") },
  { id: "trading", label: t("交易") },
  { id: "control", label: t("控制") },
];

export const vnextModules: VNextModule[] = [
  { id: "dashboard", path: "/", label: t("今日总览"), caption: t("流水线与数据状态"), group: "research", icon: ChartLineUp, keywords: t("dashboard overview health pipeline 总览 健康 流水线 数据 截止") },
  { id: "market-intelligence", path: "/market-intelligence", label: t("市场情报"), caption: t("热度 行业 财务 基金"), group: "research", icon: Fire, keywords: t("market fuyao hot stock dragon tiger industry concept financial fund etf reits 行情 热榜 龙虎榜 行业 概念 财务 基金") },
  { id: "factor", path: "/factors", label: t("因子实验室"), caption: t("单因子读数 模型的输入 因子发现"), group: "research", icon: Atom, keywords: t("factor alpha ic 因子 模型") },
  { id: "fusion", path: "/fusion", label: t("因子融合"), caption: t("多因子加权搜索"), group: "research", icon: Sparkle, keywords: t("fusion blend pareto frontier robustness pbo dsr spa 融合 前沿 稳健") },
  { id: "strategy-studio", path: "/strategy", label: t("策略实验室"), caption: t("编写与提交"), group: "research", icon: Strategy, keywords: t("strategy authoring factor model portfolio backtest risk 策略 编写 回测 风控") },
  { id: "runs", path: "/runs", label: t("研究运行"), caption: t("结论与诊断"), group: "research", icon: Gauge, keywords: t("run job conclusion gate diagnosis retry 运行 结论 诊断 重试 闸门") },
  { id: "model", path: "/models", label: t("模型"), caption: t("结论 训练 评估"), group: "research", icon: Brain, keywords: t("model registry training experiment 模型 训练 评估") },
  { id: "backtest", path: "/backtests", label: t("回测"), caption: t("结论 净值 委托"), group: "research", icon: Flask, keywords: t("backtest strategy experiment report 回测 报告") },
  { id: "chart", path: "/stock-replay", label: t("个股图表"), caption: t("K 线 区间收益 估值"), group: "trading", icon: ChartLine, keywords: t("market chart kline stock k线 行情 个股 估值") },
  { id: "paper", path: "/paper", label: t("纸面账户"), caption: t("净值 限额 熔断"), group: "trading", icon: Wallet, keywords: t("paper account risk limit kill switch exposure position execution t+1 纸面 账户 风控 限额 熔断 持仓 执行") },
  { id: "council", path: "/council", label: t("决策议事会"), caption: t("复核与否决"), group: "control", icon: Gavel, keywords: t("council agent veto override audit evidence 议事会 否决 推翻 审计") },
  { id: "runtime", path: "/runtime", label: t("数据与产物"), caption: t("数据集 来源 文件 取数 清理"), group: "control", icon: Database, keywords: t("runtime artifact file dataset source supplier coverage download import export cleanup disk 数据 来源 供应商 产物 文件 覆盖 取数 下载 导入 导出 清理 磁盘") },
  { id: "governance", path: "/governance", label: t("上线条件"), caption: t("闸门 盲测 认证数据"), group: "control", icon: ShieldStar, keywords: t("governance live readiness blind test certificate gate 上线 实盘 条件 治理 盲测 揭盲 证书 闸门") },
  { id: "settings", path: "/settings", label: t("数据源密钥"), caption: t("连接状态"), group: "control", icon: Gear, keywords: t("settings system connection api key credential 设置 连接 密钥") },
  { id: "help", path: "/help", label: t("帮助中心"), caption: t("使用说明"), group: "control", icon: Question, keywords: t("help keyboard guide 帮助") },
];

/** A view of a page that is asked for by its own name; the search finds it when something is typed. */
export const vnextViews = [
  { id: "model-inputs", path: "/factors?view=model", label: t("混合模型的输入"), caption: t("因子实验室"), keywords: t("混合模型 混合多因子 hybrid model alpha_c37") },
];

/** For an address no page answers to: its tab says so instead of posing as the landing page. */
const UNKNOWN_PAGE: VNextModule = { id: "unknown", path: "", label: t("没有这个页面"), caption: "", group: "control", icon: Question, keywords: "" };

/** Removed pages and the page that took over; saved tabs and old links use it. */
const RETIRED_PATHS: Record<string, string> = {
  "/fuyao-research": "/market-intelligence",
  "/market-playbooks": "/market-intelligence",
  "/fund-research": "/market-intelligence?view=funds",
  "/selection": "/backtests",
  "/reports": "/backtests",
  "/parity": "/help",
  "/risk": "/paper",
  "/t-plus-one": "/paper",
  "/training": "/models",
};

export function currentPath(path: string): string {
  return RETIRED_PATHS[new URL(path, window.location.origin).pathname] ?? path;
}

export function moduleForVNextPath(path: string): VNextModule {
  const { pathname } = new URL(path, window.location.origin);
  return vnextModules.find((module) => module.path === pathname) ?? UNKNOWN_PAGE;
}
