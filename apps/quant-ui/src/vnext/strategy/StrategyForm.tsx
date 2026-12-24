import type { StrategyDefaults, StrategyDraft } from "../../api/types";
import { formatNumber, formatPercent } from "../../utils/format";
import { NumberField, NumbersField, SelectField, TextField } from "../workbench/fields";
import { PRESETS, candidateCount, horizonsOf, withHorizons, withWeight, withoutBenchmark, type Draft } from "./draft";

const FACTORS = [
  ["all_reviewed", "全部已审核因子"], ["alpha181", "A 股价量（alpha181）"], ["alpha101", "通用价量（alpha101）"],
  ["cicc_ashare80", "A 股基本面（cicc_ashare80）"], ["basic", "少量基础因子"],
] as const;
const MODELS = [["ridge", "Ridge（线性，可解释）"], ["ft_transformer", "FT-Transformer（深度模型，需要 GPU）"]] as const;
const BLENDS = [
  ["adaptive_oos", "按早期样本外表现加权"], ["balanced", "偏中周期（20、60 天）"], ["short_tactical", "偏短周期（1、5 天）"],
  ["long_fundamental", "偏长周期（20、60、120 天）"], ["primary_only", "只用主周期"],
] as const;
const SCREENING = [["pretrain", "训练前去掉冗余和不稳定的因子"], ["evaluate_only", "只评估，不删除"], ["off", "不筛选"]] as const;
const OBJECTIVES = [["max_expected_alpha", "预期收益最大"], ["mean_variance", "收益与方差平衡"], ["min_variance", "方差最小"]] as const;
const WEIGHTINGS = [["rank", "按排名"], ["equal", "等权"], ["softmax", "按分数（softmax）"]] as const;
const SPLITS = [["rolling", "固定长度，向前滚动"], ["expanding", "从头累积"]] as const;
const DO_T = [
  ["off", "不做"], ["daily_swing", "日线择时：按 ATR 入场，持有期内少动"],
  ["intraday", "分钟级做 T：只能作对照"], ["both", "两者分别对照"],
] as const;
const FUNDAMENTAL = [["off", "不用"], ["auto", "用早期样本外数据挑选阈值"], ["fixed", "用固定阈值"]] as const;
const FILES = [
  ["synthesizedFactorsPath", "新因子（已审核）", ""], ["sectorMapPath", "行业归属", "没有它，行业上限不生效。"],
  ["valuationPath", "估值数据", ""], ["disclosuresPath", "披露日期", ""],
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
    <section className="atlas-surface" aria-label="研究方案">
      <header className="atlas-surface-header"><h2>研究方案</h2>{defaults ? <small>认证数据 {defaults.start} 至 {defaults.end}，{formatNumber(defaults.symbols, 0)} 只股票</small> : null}</header>
      <div className="atlas-surface-body atlas-form">
        <TextField label="名称" value={draft.name} wide placeholder="例如：小盘反转，周频" onCommit={(name) => onChange({ name })} />
        <TextField label="研究假设" wide rows={2} value={draft.hypothesis} placeholder="为什么这个信号应该有效，在什么市场里有效" onCommit={(hypothesis) => onChange({ hypothesis })} />
        <TextField label="放弃条件" wide rows={2} value={draft.invalidationCriteria} placeholder="看到什么结果就停止，不再调参" onCommit={(invalidationCriteria) => onChange({ invalidationCriteria })} />
        <SelectField
          label="方案" value={draft.researchPreset}
          hint={`单票不超过 ${formatPercent(draft.maxWeightPerName, 0)}，换手不超过 ${formatPercent(draft.maxTurnover, 0)}，回撤超过 ${formatPercent(draft.riskLimits.maxDrawdown, 0)} 即不通过。`}
          options={[...PRESETS.map(({ id, label }) => [id, label] as const), ...(draft.researchPreset === "custom" ? [["custom", "自定义"] as const] : [])]}
          onChange={(preset) => onChange({ ...PRESETS.find(({ id }) => id === preset)?.values, researchPreset: preset })}
        />
        <SelectField label="因子" value={draft.factorLibrary} options={FACTORS} onChange={(factorLibrary) => onChange({ factorLibrary })} />
        <SelectField label="模型" value={draft.model} options={MODELS} onChange={(model) => onChange({ model, requireGpu: model === "ft_transformer" })} />
        <fieldset className="atlas-field">
          <legend>预测周期（交易日）</legend>
          <div className="atlas-row">
            {offered.map((horizon) => (
              <label className="atlas-check" key={horizon}>
                <input type="checkbox" checked={horizons.includes(horizon)} disabled={horizons.length === 1 && horizons[0] === horizon} onChange={(event) => onChange(withHorizons(draft, event.target.checked ? [...horizons, horizon] : horizons.filter((item) => item !== horizon)))} />
                {horizon} 天
              </label>
            ))}
          </div>
        </fieldset>
        <SelectField label="主周期" value={String(draft.primaryHorizon)} options={horizons.map((horizon) => [String(horizon), `${horizon} 天`] as const)} onChange={(horizon) => onChange({ primaryHorizon: Number(horizon) })} />
        <SelectField label="股票范围" value={draft.universeScope} options={[["pilot", "试点：一部分股票"], ["full", "全市场"]]} onChange={(universeScope) => onChange({ universeScope })} />
        {pilot ? <TextField label="股票清单文件" code value={draft.universeSymbolsFile ?? ""} placeholder={draft.universeSymbols ? "" : defaults?.symbolsFile ?? ""} hint="每行一只。留空用默认的试点清单。" onCommit={(universeSymbolsFile) => onChange({ universeSymbolsFile })} /> : null}
        {pilot ? <TextField label="或直接填代码" code value={draft.universeSymbols ?? ""} placeholder="600519.SH, 000001.SZ" onCommit={(universeSymbols) => onChange({ universeSymbols: universeSymbols.replace(/[\s，、]+/g, ",").replace(/,+/g, ",") })} /> : null}
        <Weight label="收益" note={draft.benchmarkSymbol ? undefined : `回撤占 ${formatPercent(weights.drawdownControl, 0)}`} value={weights.annualReturn} onChange={(value) => onChange(withWeight(draft, "annualReturn", value))} />
        {draft.benchmarkSymbol ? <Weight label="回撤" value={weights.drawdownControl} onChange={(value) => onChange(withWeight(draft, "drawdownControl", value))} /> : null}
        {draft.benchmarkSymbol ? <Weight label="超额" value={weights.excessReturn} onChange={(value) => onChange(withWeight(draft, "excessReturn", value))} /> : null}
      </div>

      <details>
        <summary>组合与验收标准</summary>
        <div className="atlas-surface-body atlas-form">
          <NumbersField label="持仓数量候选" values={draft.topKCandidates} min={5} max={500} hint={`现在共 ${candidateCount(draft)} 个候选组合，每个都计入试验次数。`} onCommit={(topKCandidates) => onChange({ topKCandidates })} />
          <NumberField label="单票上限" percent value={draft.maxWeightPerName} min={0.01} max={0.25} onCommit={(maxWeightPerName) => onChange({ maxWeightPerName })} />
          <NumberField label="行业上限" percent value={draft.maxSectorWeight} min={0.05} max={1} hint={draft.sectorMapPath ? undefined : "没有行业归属文件，这项不生效。"} onCommit={(maxSectorWeight) => onChange({ maxSectorWeight })} />
          <NumberField label="换手上限" percent value={draft.maxTurnover} min={0.05} max={2} onCommit={(maxTurnover) => onChange({ maxTurnover })} />
          <SelectField label="优化目标" value={draft.objective} options={OBJECTIVES} onChange={(objective) => onChange({ objective })} />
          <SelectField label="权重分配" value={draft.weighting} options={WEIGHTINGS} onChange={(weighting) => onChange({ weighting })} />
          <NumberField label="初始资金（元）" value={draft.initialCash} min={100_000} max={10_000_000_000} hint="10 万到 100 亿" onCommit={(initialCash) => onChange({ initialCash })} />
          <TextField label="基准代码" code value={draft.benchmarkSymbol ?? ""} hint="必须在行情面板里。认证面板只有个股，没有指数。" onCommit={(benchmarkSymbol) => onChange(benchmarkSymbol ? { benchmarkSymbol } : withoutBenchmark(draft))} />
          <NumberField label="允许的最大回撤" percent value={draft.riskLimits.maxDrawdown} min={0.01} max={0.8} onCommit={(maxDrawdown) => onChange({ riskLimits: { ...draft.riskLimits, maxDrawdown } })} />
          <NumberField label="最低 Sharpe" value={draft.riskLimits.minSharpe} min={-5} max={10} onCommit={(minSharpe) => onChange({ riskLimits: { ...draft.riskLimits, minSharpe } })} />
          <SelectField label="T+1 合规做 T" value={draft.doTMode} options={DO_T} hint="分钟级做 T 没有可实现的收益，历史验证的结论是不启用。" onChange={(doTMode) => onChange({ doTMode })} />
          {draft.doTMode === "intraday" || draft.doTMode === "both" ? <TextField label="分钟行情文件" code value={draft.minutePanelPath ?? ""} onCommit={(minutePanelPath) => onChange({ minutePanelPath })} /> : null}
        </div>
      </details>
      <details>
        <summary>训练与防过拟合标准</summary>
        <div className="atlas-surface-body atlas-form">
          <NumberField label="滚动折数" value={draft.nSplits} min={2} max={20} hint="每折评估 20 个交易日。" onCommit={(nSplits) => onChange({ nSplits: Math.round(nSplits) })} />
          <SelectField label="训练窗口" value={draft.splitMode} options={SPLITS} onChange={(splitMode) => onChange({ splitMode })} />
          <SelectField label="多个周期怎么合并" value={draft.horizonBlendMethod} options={BLENDS} onChange={(horizonBlendMethod) => onChange({ horizonBlendMethod })} />
          <SelectField label="因子筛选" value={draft.factorScreeningMode} options={SCREENING} onChange={(factorScreeningMode) => onChange({ factorScreeningMode })} />
          <NumberField label="挑选组合用几天" value={draft.selectionMinOosDays} min={20} max={1260} onCommit={(selectionMinOosDays) => onChange({ selectionMinOosDays: Math.round(selectionMinOosDays) })} />
          <NumberField label="最终验收留几天" value={draft.selectionMinHoldoutDays} min={10} max={504} hint="只看一次，不参与挑选。" onCommit={(selectionMinHoldoutDays) => onChange({ selectionMinHoldoutDays: Math.round(selectionMinHoldoutDays) })} />
          <NumberField label="过拟合概率（PBO）上限" value={draft.maxPbo} min={0} max={1} onCommit={(maxPbo) => onChange({ maxPbo })} />
          <NumberField label="DSR 下限" value={draft.minDsrProbability} min={0} max={1} hint="按试验次数校正后的 Sharpe 概率。" onCommit={(minDsrProbability) => onChange({ minDsrProbability })} />
          <NumberField label="SPA 检验 p 值上限" value={draft.maxSpaPValue} min={0} max={1} onCommit={(maxSpaPValue) => onChange({ maxSpaPValue })} />
        </div>
      </details>
      <details>
        <summary>数据文件</summary>
        <div className="atlas-surface-body atlas-form">
          <TextField label="行情面板" wide code value={draft.marketPanelPath} placeholder={defaults?.marketPanelPath} hint="留空用认证数据。" onCommit={(marketPanelPath) => onChange({ marketPanelPath })} />
          <TextField label="标签" wide code value={draft.labelsPath} placeholder={defaults?.labelsPath} hint="留空用认证数据，必须和行情面板是同一次构建。" onCommit={(labelsPath) => onChange({ labelsPath })} />
          {FILES.map(([key, label, hint]) => <TextField key={key} label={label} wide code value={draft[key] ?? ""} hint={hint} onCommit={(path) => onChange({ [key]: path })} />)}
          <SelectField label="基本面预筛" value={draft.fundamentalSelectionMode} options={FUNDAMENTAL} onChange={(mode) => onChange({ fundamentalSelectionMode: mode, stockSelectionModes: mode === "off" ? ["none"] : ["none", "fundamental"] })} />
          {draft.fundamentalSelectionMode === "off" ? null : <TextField label="财务数据目录" wide code value={draft.fundamentalsRoot ?? ""} hint="只能用按公告日期记录的数据。" onCommit={(fundamentalsRoot) => onChange({ fundamentalsRoot })} />}
          {draft.fundamentalSelectionMode === "auto" ? <NumbersField label="入围分位候选" values={draft.fundamentalThresholdCandidates} min={0.05} max={0.95} onCommit={(fundamentalThresholdCandidates) => onChange({ fundamentalThresholdCandidates })} /> : null}
          {draft.fundamentalSelectionMode === "auto" ? <NumbersField label="基本面权重候选" values={draft.fundamentalBlendCandidates} min={0.05} max={1} onCommit={(fundamentalBlendCandidates) => onChange({ fundamentalBlendCandidates })} /> : null}
          {draft.fundamentalSelectionMode === "fixed" ? <NumberField label="入围分位" value={draft.fundamentalSelectionThreshold} min={0.05} max={0.95} onCommit={(fundamentalSelectionThreshold) => onChange({ fundamentalSelectionThreshold })} /> : null}
          {draft.fundamentalSelectionMode === "fixed" ? <NumberField label="基本面权重" value={draft.fundamentalBlendWeight} min={0} max={1} onCommit={(fundamentalBlendWeight) => onChange({ fundamentalBlendWeight })} /> : null}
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
      <label htmlFor={id}>挑选时更看重{label}</label>
      <input id={id} type="range" min={0} max={0.95} step={0.05} value={value} aria-valuetext={formatPercent(value, 0)} onChange={(event) => onChange(Number(event.target.value))} />
      <small>{label}占 {formatPercent(value, 0)}{note ? `，${note}` : ""}。只用来给候选组合排序，不是收益目标。</small>
    </div>
  );
}
