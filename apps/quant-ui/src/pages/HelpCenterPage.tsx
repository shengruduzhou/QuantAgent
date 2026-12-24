import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { StandingChip } from "../vnext/research/standing";
import { WorkbenchHeader } from "../vnext/workbench/InstitutionalWorkbench";
import { t } from "../i18n";

const TASKS: Array<[string, string, string]> = [
  [t("今天的流水线跑成了吗"), "/", t("失败时，今日总览写明哪一步、从哪天开始、连续几次、下一步做什么。")],
  [t("数据更新到哪一天"), "/", t("同一页列出每个数据集覆盖到的日期，和交易日历到期日。")],
  [t("有什么等我决定"), "/", t("“等你决定”列出还没有答复的问题和原因。这里只显示，在对话里答复。")],
  [t("哪些策略能用"), "/backtests", t("看“结论”一列。作废的结果默认不列出。")],
  [t("发起一次研究"), "/strategy", t("填写参数、通过预检后提交。训练和回测在后台运行。")],
  [t("一次研究的结果"), "/runs", t("运行进度、失败原因、闸门判定和产物都在这里。")],
  [t("研究问题问到哪一步了"), "/runs", t("每个问题都先登记标准再看结果。没有通过的也留在表里。")],
  [t("盲测什么时候能揭盲"), "/governance", t("“首次揭盲”逐条列出还差的条件，下面是登记过的偏离。")],
  [t("纸面账户为什么不交易"), "/paper", t("页首列出拦住委托的原因和解除方法。")],
  [t("清理磁盘"), "/runtime?view=cleanup", t("看哪些目录最占空间，删除程序确认没用的文件。")],
];

const SHORTCUTS: Array<[string, string]> = [
  [t("Ctrl 或 ⌘ + K"), t("搜索股票、因子、模型、回测或页面")],
  [t("图表：滚轮"), t("以鼠标位置为中心缩放")],
  [t("图表：左键拖拽"), t("平移时间窗口")],
  [t("图表：← →"), t("平移")],
  [t("图表：+ −"), t("缩放")],
  [t("图表：End / Home"), t("跳到最新 / 显示全部")],
];

function Section({ title, children }: { title: string; children: ReactNode }): JSX.Element {
  return <section className="atlas-surface"><header className="atlas-surface-header"><h2>{title}</h2></header><div className="atlas-surface-body">{children}</div></section>;
}

export function HelpCenterPage(): JSX.Element {
  return (
    <div className="page institutional-workbench">
      <WorkbenchHeader eyebrow={t("系统")} title={t("帮助中心")} description={t("研究和纸面模拟用的工作站，不会向券商发出真实委托。")} />
      <Section title={t("想知道什么，看哪里")}>
        <dl className="atlas-facts" data-labels="wide">{TASKS.map(([question, path, answer]) => <div key={question}><dt><Link to={path}>{question}</Link></dt><dd>{answer}</dd></div>)}</dl>
      </Section>
      <Section title={t("结论的含义")}>
        <dl className="atlas-facts">
          <div><dt><StandingChip result={{ standing: "withdrawn" }} /></dt><dd>{t("数据、成交时点或评估窗口有错。数字不能引用，保留只为审计。")}</dd></div>
          <div><dt><StandingChip result={{ standing: "failed" }} /></dt><dd>{t("没有达到预先登记的标准。这是研究结论，不是程序故障。")}</dd></div>
          <div><dt><StandingChip result={{ standing: "unverified" }} /></dt><dd>{t("没有做过预先登记的检验，不能当作有效。")}</dd></div>
          <div><dt><StandingChip result={{ standing: "passed" }} /></dt><dd>{t("达到预先登记的标准。上线前仍需人工复核。")}</dd></div>
          <div><dt>{t("未知、未测量")}</dt><dd>{t("没有证据。不等于零，也不等于正常。")}</dd></div>
        </dl>
      </Section>
      <Section title={t("快捷键")}>
        <dl className="atlas-facts" data-labels="wide">{SHORTCUTS.map(([keys, action]) => <div key={keys}><dt><kbd>{keys}</kbd></dt><dd>{action}</dd></div>)}</dl>
      </Section>
    </div>
  );
}
