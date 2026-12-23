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
  { id: "factor", path: "/factors", label: "因子实验室", caption: "单因子读数 因子发现", group: "research", icon: Atom, keywords: "factor alpha ic 因子" },
  { id: "fusion", path: "/fusion", label: "因子融合", caption: "多因子加权搜索", group: "research", icon: Sparkle, keywords: "fusion blend pareto frontier robustness pbo dsr spa 融合 前沿 稳健" },
  { id: "strategy-studio", path: "/strategy", label: "策略实验室", caption: "编写与提交", group: "research", icon: Strategy, keywords: "strategy authoring factor model portfolio backtest risk 策略 编写 回测 风控" },
  { id: "runs", path: "/runs", label: "研究运行", caption: "结论与诊断", group: "research", icon: Gauge, keywords: "run job conclusion gate diagnosis retry 运行 结论 诊断 重试 闸门" },
  { id: "model", path: "/models", label: "模型", caption: "结论 训练 评估", group: "research", icon: Brain, keywords: "model registry training experiment 模型 训练 评估" },
  { id: "backtest", path: "/backtests", label: "回测", caption: "结论 净值 委托", group: "research", icon: Flask, keywords: "backtest strategy experiment report 回测 报告" },
  { id: "chart", path: "/stock-replay", label: "个股图表", caption: "K 线 区间收益 估值", group: "trading", icon: ChartLine, keywords: "market chart kline stock k线 行情 个股 估值" },
  { id: "paper", path: "/paper", label: "纸面账户", caption: "净值 限额 熔断", group: "trading", icon: Wallet, keywords: "paper account risk limit kill switch exposure position execution t+1 纸面 账户 风控 限额 熔断 持仓 执行" },
  { id: "council", path: "/council", label: "决策议事会", caption: "复核与否决", group: "control", icon: Gavel, keywords: "council agent veto override audit evidence 议事会 否决 推翻 审计" },
  { id: "runtime", path: "/runtime", label: "数据与产物", caption: "数据集 文件 取数 清理", group: "control", icon: Database, keywords: "runtime artifact file dataset coverage download import export cleanup disk 数据 产物 文件 覆盖 取数 下载 导入 导出 清理 磁盘" },
  { id: "governance", path: "/governance", label: "上线条件", caption: "闸门 盲测 认证数据", group: "control", icon: ShieldStar, keywords: "governance live readiness blind test certificate gate 上线 实盘 条件 治理 盲测 揭盲 证书 闸门" },
  { id: "settings", path: "/settings", label: "数据源密钥", caption: "连接状态", group: "control", icon: Gear, keywords: "settings system connection api key credential 设置 连接 密钥" },
  { id: "help", path: "/help", label: "帮助中心", caption: "使用说明", group: "control", icon: Question, keywords: "help keyboard guide 帮助" },
];

/** For an address no page answers to: its tab says so instead of posing as the landing page. */
const UNKNOWN_PAGE: VNextModule = { id: "unknown", path: "", label: "没有这个页面", caption: "", group: "control", icon: Question, keywords: "" };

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
