import type { StrategyDefaults, StrategyDraft } from "../../api/types";
import { formatNumber, formatPercent } from "../../utils/format";
import { NumberField, NumbersField, SelectField, TextField } from "../workbench/fields";
import { PRESETS, candidateCount, horizonsOf, withHorizons, withWeight, withoutBenchmark, type Draft } from "./draft";
import { t } from "../../i18n";

const FACTORS = [
  ["all_reviewed", t("全部已审核因子")], ["alpha181", t("A 股价量（alpha181）")], ["alpha101", t("通用价量（alpha101）")],
  ["cicc_ashare80", t("A 股基本面（cicc_ashare80）")], ["basic", t("少量基础因子")],
] as const;
const MODELS = [["ridge", t("Ridge（线性，可解释）")], ["ft_transformer", t("FT-Transformer（深度模型，需要 GPU）")]] as const;
const BLENDS = [
  ["adaptive_oos", t("按早期样本外表现加权")], ["balanced", t("偏中周期（20、60 天）")], ["short_tactical", t("偏短周期（1、5 天）")],
  ["long_fundamental", t("偏长周期（20、60、120 天）")], ["primary_only", t("只用主周期")],
] as const;
const SCREENING = [["pretrain", t("训练前去掉冗余和不稳定的因子")], ["evaluate_only", t("只评估，不删除")], ["off", t("不筛选")]] as const;
const OBJECTIVES = [["max_expected_alpha", t("预期收益最大")], ["mean_variance", t("收益与方差平衡")], ["min_variance", t("方差最小")]] as const;
const WEIGHTINGS = [["rank", t("按排名")], ["equal", t("等权")], ["softmax", t("按分数（softmax）")]] as const;
const SPLITS = [["rolling", t("固定长度，向前滚动")], ["expanding", t("从头累积")]] as const;
const DO_T = [
  ["off", t("不做")], ["daily_swing", t("日线择时：按 ATR 入场，持有期内少动")],
  ["intraday", t("分钟级做 T：只能作对照")], ["both", t("两者分别对照")],
] as const;
const FUNDAMENTAL = [["off", t("不用")], ["auto", t("用早期样本外数据挑选阈值")], ["fixed", t("用固定阈值")]] as const;
const FILES = [
  ["synthesizedFactorsPath", t("新因子（已审核）"), ""], ["sectorMapPath", t("行业归属"), t("没有它，行业上限不生效。")],
  ["valuationPath", t("估值数据"), ""], ["disclosuresPath", t("披露日期"), ""],
] as const;

/** The research plan. What a run needs first is in view; the rest opens on request. */
export function StrategyForm({ draft, defaults, available, onChange }: {
  draft: Draft;
  defaults: StrategyDefaults | null | undefined;
  /** Horizons the chosen labels contain. */
  available: number[];
  onChange: (change: Partial<StrategyDraft>) => void;
}): JSX.Element {
  const horizons = horizonsOf(draft);
  const offered = [...new Set([...available, ...horizons])].sort((a, b) => a - b);
  const pilot = draft.universeScope === "pilot";
  const weights = draft.objectiveWeights;
  return (
    <section className="atlas-surface" aria-label={t("研究方案")}>
      <header className="atlas-surface-header"><h2>{t("研究方案")}</h2>{defaults ? <small>{t("认证数据 {0} 至 {1}，{2} 只股票", defaults.start, defaults.end, formatNumber(defaults.symbols, 0))}</small> : null}</header>
      <div className="atlas-surface-body atlas-form">
        <TextField label={t("名称")} value={draft.name} wide placeholder={t("例如：小盘反转，周频")} onCommit={(name) => onChange({ name })} />
        <TextField label={t("研究假设")} wide rows={2} value={draft.hypothesis} placeholder={t("为什么这个信号应该有效，在什么市场里有效")} onCommit={(hypothesis) => onChange({ hypothesis })} />
        <TextField label={t("放弃条件")} wide rows={2} value={draft.invalidationCriteria} placeholder={t("看到什么结果就停止，不再调参")} onCommit={(invalidationCriteria) => onChange({ invalidationCriteria })} />
        <SelectField
          label={t("预设方案")} value={draft.researchPreset}
          hint={t("单票不超过 {0}，换手不超过 {1}，回撤超过 {2} 即不通过。", formatPercent(draft.maxWeightPerName, 0), formatPercent(draft.maxTurnover, 0), formatPercent(draft.riskLimits.maxDrawdown, 0))}
          options={[...PRESETS.map(({ id, label }) => [id, label] as const), ...(draft.researchPreset === "custom" ? [["custom", t("自定义")] as const] : [])]}
          onChange={(preset) => onChange({ ...PRESETS.find(({ id }) => id === preset)?.values, researchPreset: preset })}
        />
        <SelectField label={t("因子库")} value={draft.factorLibrary} options={FACTORS} onChange={(factorLibrary) => onChange({ factorLibrary })} />
        <SelectField label={t("模型种类")} value={draft.model} options={MODELS} onChange={(model) => onChange({ model, requireGpu: model === "ft_transformer" })} />
        <fieldset className="atlas-field">
          <legend>{t("预测周期（交易日）")}</legend>
          <div className="atlas-row">
            {offered.map((horizon) => (
              <label className="atlas-check" key={horizon}>
                <input type="checkbox" checked={horizons.includes(horizon)} disabled={horizons.length === 1 && horizons[0] === horizon} onChange={(event) => onChange(withHorizons(draft, event.target.checked ? [...horizons, horizon] : horizons.filter((item) => item !== horizon)))} />
                {t("{0} 天", horizon)}</label>
            ))}
          </div>
        </fieldset>
        <SelectField label={t("主周期")} value={String(draft.primaryHorizon)} options={horizons.map((horizon) => [String(horizon), t("{0} 天", horizon)] as const)} onChange={(horizon) => onChange({ primaryHorizon: Number(horizon) })} />
        <SelectField label={t("股票范围")} value={draft.universeScope} options={[["pilot", t("试点：一部分股票")], ["full", t("全市场")]]} onChange={(universeScope) => onChange({ universeScope })} />
        {pilot ? <TextField label={t("股票清单文件")} code value={draft.universeSymbolsFile ?? ""} placeholder={draft.universeSymbols ? "" : defaults?.symbolsFile ?? ""} hint={t("每行一只。留空用默认的试点清单。")} onCommit={(universeSymbolsFile) => onChange({ universeSymbolsFile })} /> : null}
        {pilot ? <TextField label={t("或直接填代码")} code value={draft.universeSymbols ?? ""} placeholder="600519.SH, 000001.SZ" onCommit={(universeSymbols) => onChange({ universeSymbols: universeSymbols.replace(/[\s，、]+/g, ",").replace(/,+/g, ",") })} /> : null}
        <Weight label={t("收益")} note={draft.benchmarkSymbol ? undefined : t("回撤占 {0}", formatPercent(weights.drawdownControl, 0))} value={weights.annualReturn} onChange={(value) => onChange(withWeight(draft, "annualReturn", value))} />
        {draft.benchmarkSymbol ? <Weight label={t("回撤")} value={weights.drawdownControl} onChange={(value) => onChange(withWeight(draft, "drawdownControl", value))} /> : null}
        {draft.benchmarkSymbol ? <Weight label={t("超额")} value={weights.excessReturn} onChange={(value) => onChange(withWeight(draft, "excessReturn", value))} /> : null}
      </div>

      <details>
        <summary>{t("组合与验收标准")}</summary>
        <div className="atlas-surface-body atlas-form">
          <NumbersField label={t("持仓数量候选")} values={draft.topKCandidates} min={5} max={500} hint={t("现在共 {0} 个候选组合，每个都计入试验次数。", candidateCount(draft))} onCommit={(topKCandidates) => onChange({ topKCandidates })} />
          <NumberField label={t("单票上限")} percent value={draft.maxWeightPerName} min={0.01} max={0.25} onCommit={(maxWeightPerName) => onChange({ maxWeightPerName })} />
          <NumberField label={t("行业上限")} percent value={draft.maxSectorWeight} min={0.05} max={1} hint={draft.sectorMapPath ? undefined : t("没有行业归属文件，这项不生效。")} onCommit={(maxSectorWeight) => onChange({ maxSectorWeight })} />
          <NumberField label={t("换手上限")} percent value={draft.maxTurnover} min={0.05} max={2} onCommit={(maxTurnover) => onChange({ maxTurnover })} />
          <SelectField label={t("优化目标")} value={draft.objective} options={OBJECTIVES} onChange={(objective) => onChange({ objective })} />
          <SelectField label={t("权重分配")} value={draft.weighting} options={WEIGHTINGS} onChange={(weighting) => onChange({ weighting })} />
          <NumberField label={t("初始资金（元）")} value={draft.initialCash} min={100_000} max={10_000_000_000} hint={t("10 万到 100 亿")} onCommit={(initialCash) => onChange({ initialCash })} />
          <TextField label={t("基准代码")} code value={draft.benchmarkSymbol ?? ""} hint={t("必须在行情面板里。认证面板只有个股，没有指数。")} onCommit={(benchmarkSymbol) => onChange(benchmarkSymbol ? { benchmarkSymbol } : withoutBenchmark(draft))} />
          <NumberField label={t("允许的最大回撤")} percent value={draft.riskLimits.maxDrawdown} min={0.01} max={0.8} onCommit={(maxDrawdown) => onChange({ riskLimits: { ...draft.riskLimits, maxDrawdown } })} />
          <NumberField label={t("最低 Sharpe")} value={draft.riskLimits.minSharpe} min={-5} max={10} onCommit={(minSharpe) => onChange({ riskLimits: { ...draft.riskLimits, minSharpe } })} />
          <SelectField label={t("T+1 合规做 T")} value={draft.doTMode} options={DO_T} hint={t("分钟级做 T 没有可实现的收益，历史验证的结论是不启用。")} onChange={(doTMode) => onChange({ doTMode })} />
          {draft.doTMode === "intraday" || draft.doTMode === "both" ? <TextField label={t("分钟行情文件")} code value={draft.minutePanelPath ?? ""} onCommit={(minutePanelPath) => onChange({ minutePanelPath })} /> : null}
        </div>
      </details>
      <details>
        <summary>{t("训练与防过拟合标准")}</summary>
        <div className="atlas-surface-body atlas-form">
          <NumberField label={t("滚动折数")} value={draft.nSplits} min={2} max={20} hint={t("每折评估 20 个交易日。")} onCommit={(nSplits) => onChange({ nSplits: Math.round(nSplits) })} />
          <SelectField label={t("训练窗口")} value={draft.splitMode} options={SPLITS} onChange={(splitMode) => onChange({ splitMode })} />
          <SelectField label={t("多个周期怎么合并")} value={draft.horizonBlendMethod} options={BLENDS} onChange={(horizonBlendMethod) => onChange({ horizonBlendMethod })} />
          <SelectField label={t("因子筛选")} value={draft.factorScreeningMode} options={SCREENING} onChange={(factorScreeningMode) => onChange({ factorScreeningMode })} />
          <NumberField label={t("挑选组合用几天")} value={draft.selectionMinOosDays} min={20} max={1260} onCommit={(selectionMinOosDays) => onChange({ selectionMinOosDays: Math.round(selectionMinOosDays) })} />
          <NumberField label={t("最终验收留几天")} value={draft.selectionMinHoldoutDays} min={10} max={504} hint={t("只看一次，不参与挑选。")} onCommit={(selectionMinHoldoutDays) => onChange({ selectionMinHoldoutDays: Math.round(selectionMinHoldoutDays) })} />
          <NumberField label={t("过拟合概率（PBO）上限")} value={draft.maxPbo} min={0} max={1} onCommit={(maxPbo) => onChange({ maxPbo })} />
          <NumberField label={t("DSR 下限")} value={draft.minDsrProbability} min={0} max={1} hint={t("按试验次数校正后的 Sharpe 概率。")} onCommit={(minDsrProbability) => onChange({ minDsrProbability })} />
          <NumberField label={t("SPA 检验 p 值上限")} value={draft.maxSpaPValue} min={0} max={1} onCommit={(maxSpaPValue) => onChange({ maxSpaPValue })} />
        </div>
      </details>
      <details>
        <summary>{t("数据文件")}</summary>
        <div className="atlas-surface-body atlas-form">
          <TextField label={t("行情面板")} wide code value={draft.marketPanelPath} placeholder={defaults?.marketPanelPath} hint={t("留空用认证数据。")} onCommit={(marketPanelPath) => onChange({ marketPanelPath })} />
          <TextField label={t("收益标签")} wide code value={draft.labelsPath} placeholder={defaults?.labelsPath} hint={t("留空用认证数据，必须和行情面板是同一次构建。")} onCommit={(labelsPath) => onChange({ labelsPath })} />
          {FILES.map(([key, label, hint]) => <TextField key={key} label={label} wide code value={draft[key] ?? ""} hint={hint} onCommit={(path) => onChange({ [key]: path })} />)}
          <SelectField label={t("基本面预筛")} value={draft.fundamentalSelectionMode} options={FUNDAMENTAL} onChange={(mode) => onChange({ fundamentalSelectionMode: mode, stockSelectionModes: mode === "off" ? ["none"] : ["none", "fundamental"] })} />
          {draft.fundamentalSelectionMode === "off" ? null : <TextField label={t("财务数据目录")} wide code value={draft.fundamentalsRoot ?? ""} hint={t("只能用按公告日期记录的数据。")} onCommit={(fundamentalsRoot) => onChange({ fundamentalsRoot })} />}
          {draft.fundamentalSelectionMode === "auto" ? <NumbersField label={t("入围分位候选")} values={draft.fundamentalThresholdCandidates} min={0.05} max={0.95} onCommit={(fundamentalThresholdCandidates) => onChange({ fundamentalThresholdCandidates })} /> : null}
          {draft.fundamentalSelectionMode === "auto" ? <NumbersField label={t("基本面权重候选")} values={draft.fundamentalBlendCandidates} min={0.05} max={1} onCommit={(fundamentalBlendCandidates) => onChange({ fundamentalBlendCandidates })} /> : null}
          {draft.fundamentalSelectionMode === "fixed" ? <NumberField label={t("入围分位")} value={draft.fundamentalSelectionThreshold} min={0.05} max={0.95} onCommit={(fundamentalSelectionThreshold) => onChange({ fundamentalSelectionThreshold })} /> : null}
          {draft.fundamentalSelectionMode === "fixed" ? <NumberField label={t("基本面权重")} value={draft.fundamentalBlendWeight} min={0} max={1} onCommit={(fundamentalBlendWeight) => onChange({ fundamentalBlendWeight })} /> : null}
        </div>
      </details>
    </section>
  );
}

/** How candidates that pass are ordered. A preference, not a return the strategy promises. */
function Weight({ label, note, value, onChange }: { label: string; note?: string; value: number; onChange: (value: number) => void }): JSX.Element {
  const id = `strategy-weight-${label}`;
  return (
    <div className="atlas-field">
      <label htmlFor={id}>{t("{0}在挑选时的比重", label)}</label>
      <input id={id} type="range" min={0} max={0.95} step={0.05} value={value} aria-valuetext={formatPercent(value, 0)} onChange={(event) => onChange(Number(event.target.value))} />
      <small>{t("{0}占 {1}{2}。只用来给候选组合排序，不是收益目标。", label, formatPercent(value, 0), note ? t("，{0}", note) : "")}</small>
    </div>
  );
}
