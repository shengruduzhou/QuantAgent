import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { StandingChip } from "../vnext/research/standing";
import { WorkbenchHeader } from "../vnext/workbench/InstitutionalWorkbench";
import type { TermId } from "../vnext/workbench/Term";
import { t } from "../i18n";

const TASKS: Array<[string, string, string]> = [
  [t("今天的流水线跑成了吗"), "/", t("失败时，今日总览写明哪一步、从哪天开始、连续几次、下一步做什么。")],
  [t("数据更新到哪一天"), "/", t("同一页列出每个数据集覆盖到的日期，和交易日历到期日。")],
  [t("研究用的数据从哪里来"), "/runtime?view=sources", t("每个来源有哪几年、检查通过没有、有什么限制，哪些研究问题用到它。")],
  [t("有什么等我决定"), "/", t("“等你决定”列出还没有答复的问题、每个答复的后果和不答复会怎样。点一个答复就会复制，粘贴到和 Claude 的对话里才算答复。")],
  [t("哪些策略能用"), "/backtests", t("看“结论”一列。作废的结果默认不列出。")],
  [t("发起一次研究"), "/strategy", t("填写参数、通过预检后提交。训练和回测在后台运行。")],
  [t("一次研究的结果"), "/runs", t("运行进度、失败原因、闸门判定和产物都在这里。")],
  [t("研究问题问到哪一步了"), "/runs", t("每个问题都先登记标准再看结果。没有通过的也留在表里。")],
  [t("盲测什么时候能揭盲"), "/governance", t("“揭盲的条件”逐条写明满足了没有。“盲测的偏离”列出与冻结时不同的地方。")],
  [t("怎样下一笔纸面委托"), "/paper", t("选股票、填股数，先看估计的价格和成本，再提交。委托按委托日期当天的收盘价成交，那天北京时间 14:57（日本时间 15:57）之前可以撤回。委托日期之后第一个工作日（周一到周五，节假日也算）的中午，结果和原因写在委托表里。")],
  [t("纸面账户为什么不交易"), "/paper", t("页首写明现在能不能下单，以及拦住委托的原因和解除方法。")],
  [t("清理磁盘"), "/runtime?view=cleanup", t("看哪些目录最占空间；只删程序点名确认没用的文件。")],
];

const SHORTCUTS: Array<[string, string]> = [
  [t("Ctrl 或 ⌘ + K"), t("搜索股票、因子、模型、回测或页面")],
  [t("图表：滚轮"), t("以鼠标位置为中心缩放")],
  [t("图表：左键拖拽"), t("平移时间窗口")],
  [t("图表：← →"), t("平移")],
  [t("图表：+ −"), t("缩放")],
  [t("图表：End / Home"), t("跳到最新 / 显示全部")],
];

const GLOSSARY: Array<[string, string, TermId?]> = [
  ["rank IC", t("因子排名和之后收益排名的相关程度，在 −1 到 1 之间。股票里 0.03 已经不算小。"), "rank-ic"],
  ["ICIR", t("每日 rank IC 的平均值除以它的波动，说明这个相关稳不稳定。"), "icir"],
  ["Sharpe", t("每天的平均收益除以它的波动，再换算成一年。没有按试验次数校正，试得越多越容易碰出高值。")],
  ["Calmar", t("年化收益除以最大回撤。")],
  ["DSR", t("如果其实没有优势，试了这么多次也碰不到这么高 Sharpe 的把握。要求至少 0.95。"), "dsr"],
  ["PBO", t("过拟合概率：样本内最好的方案，在样本外排到后一半的机会。上限 0.25。"), "pbo"],
  ["SPA", t("优越性检验：在许多方案里，最好的那个是不是只靠运气跑赢。看 p 值，越小越好。"), "spa"],
  ["ST", t("交易所给风险股票加的特别标记（风险警示）。本系统不买已知是 ST 的股票；回测里状态未知的仍可能买到。")],
  [t("做 T"), t("在已有持仓上，当天低买高卖一部分来降低成本。历史验证的结论是不启用。")],
  [t("回撤"), t("净值从最高点跌下来的幅度。")],
];

function Section({ title, children }: { title: string; children: ReactNode }): JSX.Element {
  return <section className="atlas-surface"><header className="atlas-surface-header"><h2>{title}</h2></header><div className="atlas-surface-body">{children}</div></section>;
}

export function HelpCenterPage(): JSX.Element {
  return (
    <div className="page institutional-workbench">
      <WorkbenchHeader title={t("帮助中心")} description={t("研究和纸面模拟用的工作站，不会向券商发出真实委托。")} />
      <Section title={t("想知道什么，看哪里")}>
        <dl className="atlas-facts" data-labels="wide">{TASKS.map(([question, path, answer]) => <div key={question}><dt><Link to={path}>{question}</Link></dt><dd>{answer}</dd></div>)}</dl>
      </Section>
      <Section title={t("结论的含义")}>
        <dl className="atlas-facts" data-labels="wide">
          <div><dt><StandingChip result={{ standing: "withdrawn" }} /></dt><dd>{t("数据、成交时点或评估窗口有错。数字不能引用，保留只为审计。")}</dd></div>
          <div><dt><StandingChip result={{ standing: "failed" }} /></dt><dd>{t("没有达到预先登记的标准。这是研究结论，不是程序故障。")}</dd></div>
          <div><dt><StandingChip result={{ standing: "failed", preregistration: { inconclusive: true } }} /></dt><dd>{t("没有达到标准，而且 95% 区间包含 0：数据说不清有没有优势，不等于证明了没有。")}</dd></div>
          <div><dt><StandingChip result={{ standing: "unverified" }} /></dt><dd>{t("没有做过预先登记的检验，不能当作有效。")}</dd></div>
          <div><dt><StandingChip result={{ standing: "control" }} /></dt><dd>{t("实验里用来比较的组合，不是策略，所以没有结论。")}</dd></div>
          <div><dt><StandingChip result={{ standing: "effective" }} /></dt><dd>{t("扣除成本后的优势大于零，但没有达到预先登记的全部标准，所以还不能进入下一关。")}</dd></div>
          <div><dt><StandingChip result={{ standing: "passed" }} /></dt><dd>{t("达到预先登记的标准。上线前仍需人工复核。")}</dd></div>
          <div><dt>{t("未知、未测量")}</dt><dd>{t("没有证据。不等于零，也不等于正常。")}</dd></div>
        </dl>
      </Section>
      <Section title={t("缩写和行话")}>
        <dl className="atlas-facts">{GLOSSARY.map(([term, meaning, id]) => <div key={term} id={id}><dt>{term}</dt><dd>{meaning}</dd></div>)}</dl>
      </Section>
      <Section title={t("快捷键")}>
        <dl className="atlas-facts" data-labels="wide">{SHORTCUTS.map(([keys, action]) => <div key={keys}><dt><kbd>{keys}</kbd></dt><dd>{action}</dd></div>)}</dl>
      </Section>
    </div>
  );
}
