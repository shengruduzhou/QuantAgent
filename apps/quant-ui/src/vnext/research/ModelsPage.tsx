import { useMemo } from "react";
import { ArrowRight, Brain } from "@phosphor-icons/react";
import type { EChartsOption } from "echarts";
import { Link, useNavigate } from "react-router-dom";
import type { BacktestSummary, JudgedRun, ModelDetail, ModelMetric, ModelSummary, TrainingPoint } from "../../api/types";
import { EChart } from "../../components/EChart";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { beijingTime, chinaTime, formatBytes, formatNumber, formatPercent } from "../../utils/format";
import { useVNextChartPalette } from "../theme";
import { ActionableState, TruthNotice, WorkbenchHeader } from "../workbench/InstitutionalWorkbench";
import { DataTable, type Column } from "../workbench/DataTable";
import { Fact, Path } from "../workbench/parts";
import { toRun } from "./chosen";
import { Chosen, ResultTable, useSubject } from "./ResultTable";
import { STANDING, WithdrawnNotice, WithdrawnReasons, WithdrawnToggle, countByStanding } from "./standing";
import { t, tx } from "../../i18n";

const TYPES: Record<string, string> = {
  ft_transformer: "FT-Transformer",
  ridge: t("Ridge 回归"),
  ppo_policy: t("强化学习（PPO）"),
  do_t_model_bundle: t("T+1 合规做 T"),
};

const typeName = (model: ModelSummary): string => TYPES[model.modelType] ?? model.modelType;

function period(start: string | null, end: string | null): string {
  if (!start && !end) return t("没有记录");
  return t("{0} 至 {1}", start ?? t("未知"), end ?? t("未知"));
}

const count = (value: number | null): string => (value === null ? t("没有记录") : formatNumber(value, 0));

const COLUMNS: Array<Column<ModelSummary>> = [
  { header: t("训练区间"), short: true, cell: (model) => period(model.trainStart, model.trainEnd) },
  { header: t("评估区间"), short: true, cell: (model) => period(model.evaluationStart, model.evaluationEnd) },
  { header: t("特征"), numeric: true, minor: true, fact: true, cell: (model) => count(model.featureCount) },
  { header: t("样本"), numeric: true, minor: true, fact: true, cell: (model) => (model.modelType === "ppo_policy" && model.sampleCount !== null ? t("{0} 步", count(model.sampleCount)) : count(model.sampleCount)) },
];

function metricValue(metric: ModelMetric): string {
  if (metric.unit === "ratio") return formatPercent(metric.value);
  return metric.unit === "count" ? formatNumber(metric.value, 0) : formatNumber(metric.value, 3);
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
      legend: { left: 48 },
      tooltip: { trigger: "axis", valueFormatter: (value) => (typeof value === "number" ? value.toFixed(4) : t("未记录")) },
      grid: { left: 56, right: 20, top: 32, bottom: 40 },
      xAxis: { type: "category", name: t("训练轮次"), nameLocation: "middle", nameGap: 26, data: points.map((point) => point.epoch) },
      yAxis: { type: "value", scale: true },
      series: [
        line(t("训练损失"), palette.muted, points.map((point) => point.loss), true),
        line(t("验证损失"), withdrawn ? palette.muted : palette.series[0], points.map((point) => point.validationLoss)),
      ],
    };
  }, [points, palette, withdrawn]);
  return <EChart option={option} ariaLabel={t("训练损失与验证损失随轮次变化")} style={{ height: 260 }} />;
}

function Verdict({ model, backtest }: { model: ModelSummary; backtest: BacktestSummary | undefined }): JSX.Element {
  const runs = useApi<JudgedRun[]>(["strategy-runs"], "/strategies/runs").data?.data;
  const run = runs?.find(({ runId }) => model.runPath.includes(`/runs/${runId}`))?.runId; // its strategy may be archived, and the run with it
  return (
    <aside className="atlas-surface" data-rail={model.standing === "withdrawn" ? "danger" : undefined} aria-label={t("结论")}>
      <header className="atlas-surface-header"><h2>{t("结论")}</h2><small>{STANDING[model.standing].label}</small></header>
      <div className="atlas-surface-body">
        {model.standing === "withdrawn" ? null : <ul className="reason-list">{model.standingReasons.map((reason) => <li key={reason}>{reason}</li>)}</ul>}
        <dl className="atlas-facts">
          <Fact label={t("类型")}>{typeName(model)}</Fact>
          {model.horizons.length ? <Fact label={t("预测周期")}>{model.horizons.map((days) => t("{0} 天", days)).join(t("、"))}</Fact> : null}
          <Fact label={t("训练区间")}>{period(model.trainStart, model.trainEnd)}</Fact>
          <Fact label={t("评估区间")}>{period(model.evaluationStart, model.evaluationEnd)}</Fact>
          <Fact label={t("训练数据")}>{model.dataset ? <Path>{model.dataset}</Path> : t("没有记录")}</Fact>
          <Fact label={t("记录于")}>{beijingTime(model.createdAt) ?? t("未知")}</Fact>
          <Fact label={t("目录")}><Path>{model.runPath}</Path></Fact>
        </dl>
        {backtest ? <Link className="ops-link" to={`/backtests?run=${backtest.id}`}>{tx("打开它的回测 {0}", <ArrowRight size={12} aria-hidden="true" />)}</Link> : null}
        {run ? <Link className="ops-link" to={toRun(run)}>{tx("打开训练它的运行 {0}", <ArrowRight size={12} aria-hidden="true" />)}</Link> : null}
      </div>
    </aside>
  );
}

function Detail({ model }: { model: ModelSummary }): JSX.Element {
  const detail = useApi<ModelDetail>(["model", model.id], `/models/${model.id}`);
  const backtests = useApi<BacktestSummary[]>(["backtests"], "/backtests");
  const data = detail.data?.data;
  const withdrawn = model.standing === "withdrawn";
  const suffix = withdrawn ? t("（作废）") : "";
  return (
    <div className="atlas-split">
      <Verdict model={model} backtest={backtests.data?.data.find((run) => run.path === `${model.runPath}/backtest`)} />
      <div className="atlas-stack">
        {!data ? <StateView state={detail.isPending ? "loading" : "error"} detail={detail.error?.message ?? t("正在读取训练记录。")} /> : (
          <>
            <section className="atlas-surface" aria-label={t("评估指标")} data-withdrawn={withdrawn}>
              <header className="atlas-surface-header"><h2>{t("评估指标{0}", suffix)}</h2><small>{t("评估区间：{0}", period(model.evaluationStart, model.evaluationEnd))}</small></header>
              <div className="atlas-surface-body">
                {data.metrics.length
                  ? <dl className="atlas-facts" data-columns="2">{data.metrics.map((metric) => <Fact key={metric.key} label={metric.label}><span className="atlas-figure">{metricValue(metric)}</span></Fact>)}</dl>
                  : <StateView state="empty" title={t("没有评估记录")} detail={t("训练完成不等于有效。没有严格评估的模型不能使用。")} />}
              </div>
            </section>
            {data.trainingCurve.length ? (
              <section className="atlas-surface" aria-label={t("训练曲线")}>
                <header className="atlas-surface-header"><h2>{t("训练曲线{0}", suffix)}</h2><small>{t("{0} 轮", data.trainingCurve.length)}</small></header>
                <div className="atlas-surface-body"><TrainingCurve points={data.trainingCurve} withdrawn={withdrawn} /></div>
              </section>
            ) : null}
            <section className="atlas-surface" aria-label={t("文件")}>
              <header className="atlas-surface-header"><h2>{t("文件")}</h2></header>
              <DataTable
                label={t("文件")} rows={data.files} rowKey={({ path }) => path}
                columns={[
                  { header: t("路径"), cell: ({ path }) => <Path>{path}</Path> },
                  { header: t("大小"), numeric: true, cell: ({ sizeBytes }) => formatBytes(sizeBytes) },
                  { header: t("写入（北京时间）"), short: true, cell: ({ modifiedAt }) => chinaTime(modifiedAt) },
                ]}
              />
            </section>
          </>
        )}
      </div>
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
        title={t("模型")}
        description={t("留下训练记录的模型。没有通过预先登记的检验，就不能用于决策。")}
        actions={<WithdrawnToggle count={counts.withdrawn} shown={showWithdrawn} onChange={setShowWithdrawn} />}
      />
      <p><Link className="ops-link" to="/factors?view=model">{tx("混合模型单独登记检验，输入与结果在这里看 {0}", <ArrowRight size={12} aria-hidden="true" />)}</Link></p>
      {missing ? <TruthNotice tone="warning">{t("链接指定的模型 {0} 不存在。{1}", missing, subject ? t("下面是 {0}。", typeName(subject)) : "")}</TruthNotice> : null}
      {query.isPending ? <StateView state="loading" detail={t("正在读取模型记录。")} />
        : !models ? <StateView state="error" title={t("读不到模型")} detail={query.error?.message ?? t("接口没有返回内容。")} />
          : !subject ? (
            <ActionableState
              icon={Brain}
              title={models.length ? t("没有可用的模型") : t("还没有模型")}
              detail={models.length ? t("现有 {0} 个模型全部作废，只能用于审计。", models.length) : t("从策略实验室提交一次训练，模型会出现在这里。")}
              primary={{ label: t("打开策略实验室"), onClick: () => navigate("/strategy") }}
            />
          ) : (
            <>
              {counts.passed ? null : (
                <TruthNotice tone="warning">{t("没有通过检验的模型，现在不能用任何模型做决策。共 {0} 个：{1} 个作废，{2} 个未通过，{3} 个未裁决。", models.length, counts.withdrawn, counts.failed, counts.unverified)}</TruthNotice>
              )}
              <section className="atlas-surface" aria-label={t("模型列表")}>
                <ResultTable label={t("模型列表")} results={listed} columns={COLUMNS} name={typeName} note={({ name }) => <Path>{name}</Path>} subjectId={subject.id} onSelect={select} />
              </section>
              <Chosen>
                <WithdrawnNotice result={subject} />
                <Detail key={subject.id} model={subject} />
              </Chosen>
            </>
          )}
      {models && counts.withdrawn ? <WithdrawnReasons results={models} /> : null}
    </div>
  );
}
