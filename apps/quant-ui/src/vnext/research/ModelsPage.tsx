import { useMemo, type ReactNode } from "react";
import { ArrowRight, Brain } from "@phosphor-icons/react";
import type { EChartsOption } from "echarts";
import { Link, useNavigate } from "react-router-dom";
import type { BacktestSummary, ModelDetail, ModelMetric, ModelSummary, TrainingPoint } from "../../api/types";
import { EChart } from "../../components/EChart";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { chinaTime, formatBytes, formatNumber, formatPercent } from "../../utils/format";
import { useVNextChartPalette } from "../theme";
import { ActionableState, TruthNotice, WorkbenchHeader } from "../workbench/InstitutionalWorkbench";
import { ResultTable, useSubject, type ResultColumn } from "./ResultTable";
import { STANDING, WithdrawnNotice, WithdrawnToggle, countByStanding } from "./standing";

const TYPES: Record<string, string> = {
  ft_transformer: "FT-Transformer",
  ridge: "Ridge 回归",
  ppo_policy: "强化学习（PPO）",
  do_t_model_bundle: "T+1 合规做 T",
};

const typeName = (model: ModelSummary): string => TYPES[model.modelType] ?? model.modelType;

function period(start: string | null, end: string | null): string {
  if (!start && !end) return "没有记录";
  return `${start ?? "未知"} 至 ${end ?? "未知"}`;
}

const count = (value: number | null): string => (value === null ? "未记录" : formatNumber(value, 0));

const COLUMNS: ResultColumn<ModelSummary>[] = [
  { header: "类型", cell: typeName },
  { header: "训练区间", cell: (model) => period(model.trainStart, model.trainEnd) },
  { header: "评估区间", cell: (model) => period(model.evaluationStart, model.evaluationEnd) },
  { header: "特征", numeric: true, fact: true, cell: (model) => count(model.featureCount) },
  { header: "样本", numeric: true, fact: true, cell: (model) => count(model.sampleCount) },
];

function metricValue(metric: ModelMetric): string {
  if (metric.unit === "ratio") return formatPercent(metric.value);
  return metric.unit === "count" ? formatNumber(metric.value, 0) : formatNumber(metric.value, 3);
}

function Fact({ label, children }: { label: string; children: ReactNode }): JSX.Element {
  return <div><dt>{label}</dt><dd>{children}</dd></div>;
}

function TrainingCurve({ points, withdrawn }: { points: TrainingPoint[]; withdrawn: boolean }): JSX.Element {
  const palette = useVNextChartPalette();
  const option = useMemo<EChartsOption>(() => {
    const line = (name: string, color: string, data: Array<number | null>, dashed = false) => ({
      name, type: "line" as const, data, showSymbol: false,
      lineStyle: { color, width: 2, type: dashed ? "dashed" as const : "solid" as const }, itemStyle: { color },
    });
    return {
      animation: false,
      legend: { top: 0, left: 48, data: ["训练损失", "验证损失"], itemWidth: 16, itemHeight: 2, textStyle: { fontSize: 12 } },
      tooltip: { trigger: "axis", textStyle: { fontSize: 12 }, valueFormatter: (value) => (typeof value === "number" ? value.toFixed(4) : "未记录") },
      grid: { left: 56, right: 20, top: 32, bottom: 40 },
      xAxis: { type: "category", name: "训练轮次", nameLocation: "middle", nameGap: 26, data: points.map((point) => point.epoch), axisLabel: { fontSize: 11 } },
      yAxis: { type: "value", scale: true, axisLabel: { fontSize: 11 } },
      series: [
        line("训练损失", palette.muted, points.map((point) => point.loss), true),
        line("验证损失", withdrawn ? palette.muted : palette.series[0], points.map((point) => point.validationLoss)),
      ],
    };
  }, [points, palette, withdrawn]);
  return <EChart option={option} className="chart" ariaLabel="训练损失与验证损失随轮次变化" style={{ height: 260 }} />;
}

function Verdict({ model, backtest }: { model: ModelSummary; backtest: BacktestSummary | undefined }): JSX.Element {
  const run = /\/runs\/(run_[0-9a-f]+)/.exec(model.runPath)?.[1];
  return (
    <aside className="atlas-surface" data-rail={model.standing === "withdrawn" ? "danger" : undefined} aria-label="结论">
      <header className="atlas-surface-header"><h3>结论</h3><small>{STANDING[model.standing].label}</small></header>
      <div className="atlas-surface-body">
        <ul className="reason-list">{model.standingReasons.map((reason) => <li key={reason}>{reason}</li>)}</ul>
        <dl className="atlas-facts">
          <Fact label="类型">{typeName(model)}</Fact>
          {model.horizons.length ? <Fact label="预测周期">{model.horizons.map((days) => `${days} 天`).join("、")}</Fact> : null}
          <Fact label="训练区间">{period(model.trainStart, model.trainEnd)}</Fact>
          <Fact label="评估区间">{period(model.evaluationStart, model.evaluationEnd)}</Fact>
          <Fact label="训练数据">{model.dataset ? <code>{model.dataset}</code> : "没有记录"}</Fact>
          <Fact label="记录于">{chinaTime(model.createdAt) ?? "未知"}</Fact>
          <Fact label="目录"><code>{model.runPath}</code></Fact>
        </dl>
        {backtest ? <Link className="ops-link" to={`/backtests?run=${backtest.id}`}>打开它的回测 <ArrowRight size={12} aria-hidden="true" /></Link> : null}
        {run ? <Link className="ops-link" to={`/runs?run=${run}`}>打开训练它的运行 <ArrowRight size={12} aria-hidden="true" /></Link> : null}
      </div>
    </aside>
  );
}

function Detail({ model }: { model: ModelSummary }): JSX.Element {
  const detail = useApi<ModelDetail>(["model", model.id], `/models/${model.id}`);
  const backtests = useApi<BacktestSummary[]>(["backtests"], "/backtests");
  const data = detail.data?.data;
  const withdrawn = model.standing === "withdrawn";
  const suffix = withdrawn ? "（作废）" : "";
  return (
    <div className="atlas-split">
      <div className="atlas-stack">
        {!data ? <StateView state={detail.isPending ? "loading" : "error"} detail={detail.error?.message ?? "正在读取训练记录。"} /> : (
          <>
            <section className="atlas-surface" aria-label="评估指标" data-withdrawn={withdrawn}>
              <header className="atlas-surface-header"><h3>评估指标{suffix}</h3><small>{period(model.evaluationStart, model.evaluationEnd)}</small></header>
              <div className="atlas-surface-body">
                {data.metrics.length
                  ? <dl className="atlas-facts" data-columns="2">{data.metrics.map((metric) => <Fact key={metric.key} label={metric.label}><span className="atlas-figure">{metricValue(metric)}</span></Fact>)}</dl>
                  : <StateView state="empty" title="没有评估记录" detail="训练完成不等于有效。没有严格评估的模型不能使用。" />}
              </div>
            </section>
            {data.trainingCurve.length ? (
              <section className="atlas-surface" aria-label="训练曲线">
                <header className="atlas-surface-header"><h3>训练曲线{suffix}</h3><small>{data.trainingCurve.length} 轮</small></header>
                <div className="atlas-surface-body"><TrainingCurve points={data.trainingCurve} withdrawn={withdrawn} /></div>
              </section>
            ) : null}
            <section className="atlas-surface" aria-label="文件">
              <header className="atlas-surface-header"><h3>文件</h3></header>
              <div className="atlas-scroll-x">
                <table className="atlas-grid">
                  <thead><tr><th scope="col">路径</th><th scope="col" className="num">大小</th><th scope="col">写入时间</th></tr></thead>
                  <tbody>{data.files.map((file) => <tr key={file.path}><td><code>{file.path}</code></td><td className="num">{formatBytes(file.sizeBytes)}</td><td>{chinaTime(file.modifiedAt)}</td></tr>)}</tbody>
                </table>
              </div>
            </section>
          </>
        )}
      </div>
      <Verdict model={model} backtest={backtests.data?.data.find((run) => run.path === `${model.runPath}/backtest`)} />
    </div>
  );
}

export function ModelsPage(): JSX.Element {
  const navigate = useNavigate();
  const query = useApi<ModelSummary[]>(["models"], "/models");
  const models = query.data?.data;
  const { subject, listed, missing, select, showWithdrawn, setShowWithdrawn } = useSubject(models, ["model", "modelId"]);
  const counts = countByStanding(models ?? []);

  return (
    <div className="page institutional-workbench">
      <WorkbenchHeader
        eyebrow="研究结果"
        title="模型"
        description="留下训练记录的模型。没有通过预先登记的检验，就不能用于决策。"
        actions={<WithdrawnToggle count={counts.withdrawn} shown={showWithdrawn} onChange={setShowWithdrawn} />}
      />
      {query.isPending ? <StateView state="loading" detail="正在读取模型记录。" />
        : !models ? <StateView state="error" title="读不到模型" detail={query.error?.message ?? "接口没有返回内容。"} />
          : !subject ? (
            <ActionableState
              icon={Brain}
              title={models.length ? "没有可用的模型" : "还没有模型"}
              detail={models.length ? `现有 ${models.length} 个模型全部作废，只能用于审计。` : "从策略实验室提交一次训练，模型会出现在这里。"}
              primary={{ label: "打开策略实验室", onClick: () => navigate("/strategy") }}
            />
          ) : (
            <>
              {missing ? <TruthNotice tone="warning">链接指定的模型 {missing} 不存在。下面是 {subject.name}。</TruthNotice> : null}
              {counts.passed ? null : (
                <TruthNotice tone="warning">
                  没有通过检验的模型，现在不能用任何模型做决策。共 {models.length} 个：{counts.withdrawn} 个作废，{counts.failed} 个未通过，{counts.unverified} 个未裁决。
                </TruthNotice>
              )}
              <section className="atlas-surface" aria-label="模型列表">
                <ResultTable label="模型列表" results={listed} columns={COLUMNS} name={(model) => model.name} subjectId={subject.id} onSelect={select} />
              </section>
              <WithdrawnNotice result={subject} />
              <Detail key={subject.id} model={subject} />
            </>
          )}
    </div>
  );
}
