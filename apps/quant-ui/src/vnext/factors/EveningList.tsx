import { ArrowRight } from "@phosphor-icons/react";
import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import type { Contribution, EveningList, Learner, ListedStock, ModelResult } from "../../api/types";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { formatNumber } from "../../utils/format";
import { points } from "../dashboard/GoalInterval";
import { StandingChip } from "../research/standing";
import { DataTable } from "../workbench/DataTable";
import { Field } from "../workbench/fields";
import { Path } from "../workbench/parts";
import { brokenLine, eveningLine, said, useEveningList } from "./eveningState";
import { doNotQuoteAlone, moreOrLess } from "./judged";
import { useModelResult } from "./modelState";
import { t } from "../../i18n";

type Listed = NonNullable<EveningList["list"]>;

/** The same words as in the sentences of the evening's program, so that they are said once. */
const NO_ADVICE = t("不是交易建议，不进入任何下单程序；贡献是模型的算术来源，不是原因，也不能跨学习器相加。");
const LEARNERS: Array<{ id: Learner; name: string; meaning: string }> = [
  { id: "ridge", name: t("岭回归"), meaning: t("精确的：每个数乘上它的系数，按组加起来。各组相加就是岭回归给出的分。") },
  { id: "trees", name: "LightGBM", meaning: t("决策树自带的分账办法（SHAP 值），按组加起来。连同“对所有股票都一样”的一行，相加就是它给出的分。") },
  { id: "small", name: t("前馈网络"), meaning: t("现在的输出，减去把这一组全部换成 0 时的输出。各组不必加成任何数。对公司和价格的数，0 是中间值；对缺数标记和市场状态，0 也只是中间值，不代表什么都不知道。") },
  { id: "gru", name: "GRU", meaning: t("它只读最近 60 天的价量走势：现在的输出，减去对走势一无所知时的输出。") },
];
const GROUP_NAMES: Record<string, string> = {
  company: t("公司财报"), published: t("公开研究里的价量与风险指标"), intraday: t("日内成交"), flows: t("资金、持有人、公告"), own: t("自己的因子"),
  market: t("市场状态"), flags: t("哪些数缺了"), path: t("最近 60 天的价量走势"), same: t("对所有股票都一样的部分"),
};
const partsId = (symbol: string): string => `evening-parts-${symbol}`;
const SIZES = { small: t("小"), middle: t("中"), large: t("大") };

/** Its place among the scored stocks of that evening, as a share from the top. */
export const topShare = (rank: number): number => Math.max(1, Math.ceil(Math.round((0.5 - rank) * 10000) / 100));
const top = (rank: number): string => t("前 {0}%", String(topShare(rank)));
const industryOf = (row: ListedStock): string => row.industry ?? t("没有记录");

/** Rule 4 of section 12 gives one sentence for each of the four verdicts; "cannot tell" and "closed" are published alike but for inconclusive. */
const topSentence = ({ verdict, inconclusive }: Extract<ModelResult, { state: "published" }>): string | null =>
  verdict === "PASS" ? t("开发期达到，尚未独立证实。")
    : verdict === "EFFECTIVE" ? t("开发期大于零，未过的闸门如下，不是独立证实。")
      : verdict !== "FAIL" ? null
        : inconclusive ? t("不能说它跑赢，也不能说没有。") : t("没有跑赢的证据，只供看模型怎样排序。");

/** The verdict of the one registered test, from where the page of the model has it; nothing typed a second time. The figures are the
 * test's, whichever model made a list. */
function Verdict(): JSX.Element {
  const answer = useModelResult();
  const result = answer.data?.data;
  const unmet = result?.state === "published" && result.verdict === "EFFECTIVE" ? result.conditions.filter(({ passed }) => passed !== true) : [];
  const span = result?.state === "published" && result.start && result.end ? t("登记检验的结论（检验区间 {0} 至 {1}）", result.start, result.end) : t("登记检验的结论");
  return (
    <section className="atlas-surface" data-rail="warning" aria-labelledby="evening-verdict-title">
      <header className="atlas-surface-header"><h2 id="evening-verdict-title">{span}</h2></header>
      <div className="atlas-surface-body">
        {answer.error ? <p><strong>{t("读不到检验结论。")}</strong></p>
          : answer.data === undefined ? <p>{t("正在读取。")}</p>
            : !result ? <p><strong>{t("还没有发布的检验结论。")}</strong></p>
              : result.state === "unreadable" ? <p><strong>{t("发布的结果读不了或被改过，不显示任何数字。")}</strong>{" "}<Path>{result.sourcePath}</Path></p>
                : (
                  <>
                    <p><StandingChip result={{ standing: result.standing, standingReasons: result.standingReasons, preregistration: { inconclusive: result.inconclusive } }} />{" "}
                      {t("扣除成本后每年比等权组合{0}（95% 区间 {1} 到 {2}）。", moreOrLess(result.excess.point), points(result.excess.low), points(result.excess.high))}</p>
                    <p><strong>{topSentence(result)}</strong></p>
                    {unmet.length ? <ul className="reason-list">{unmet.map(({ id, label, passed, measured }) => <li key={id}>{label}{t("：")}{t("{0}（{1}）", passed === null ? t("无法判定") : t("没有达到"), measured ?? t("没有记录"))}</li>)}</ul> : null}
                    {doNotQuoteAlone(result) ? <p><strong>{doNotQuoteAlone(result)}</strong></p> : null}
                  </>
                )}
        <p>{NO_ADVICE}</p>
        <p><Link className="ops-link" to="/factors?view=model">{t("看输入与结果")}<ArrowRight size={12} aria-hidden="true" /></Link></p>
      </div>
    </section>
  );
}

function Sentences({ title, sentences }: { title: string; sentences: string[] }): JSX.Element | null {
  return sentences.length ? <><h3>{title}</h3><ul className="reason-list">{sentences.map((one) => <li key={one}>{one}</li>)}</ul></> : null;
}

/** What the owner asks first: which day, how many, how many new, when the next one, and what has to be marked. */
function Summary({ data }: { data: EveningList }): JSX.Element {
  const { line, why } = eveningLine(data);
  const { list } = data;
  const broken = brokenLine(data.broken);
  const fresh = list?.rows.filter(({ isNew }) => isNew).length ?? 0;
  return (
    <section className="atlas-surface" aria-labelledby="evening-summary-title">
      <header className="atlas-surface-header"><h2 id="evening-summary-title">{list ? t("{0} 晚上的名单", list.day) : t("晚间名单")}</h2></header>
      <div className="atlas-surface-body">
        {broken ? <p role="alert"><strong>{broken}</strong>{" "}<Path>{data.sourcePath}</Path></p> : null}
        {list ? (
          <p><strong>{list.before === null ? t("{0} 只股票。这是第一份名单，没有上一份可比。", list.rows.length) : t("{0} 只股票，其中 {1} 只是新进的（{2} 的名单上没有）。", list.rows.length, fresh, list.before)}</strong></p>
        ) : null}
        {line ? <p role="status">{line}</p> : null}
        {why.length ? <ul className="reason-list">{why.map((one) => <li key={one.zh}>{said(one)}</li>)}</ul> : null}
        {list ? (
          <>
            {list.marks.length ? <Sentences title={t("看这份名单要记住")} sentences={list.marks.map(said)} /> : <p>{t("这份名单没有要特别标明的事。")}</p>}
            <Sentences title={t("缺了但不改变结果的")} sentences={list.told.map(said)} />
            <Sentences title={t("随名单说明")} sentences={list.said.map(said).filter((one) => one !== NO_ADVICE)} />
            <p className="atlas-note">{list.scored === null ? t("模型只学到 {0}。", list.lastTraining) : t("当晚打分 {0} 只股票；模型只学到 {1}。", list.scored, list.lastTraining)}</p>
            <details><summary>{t("这些数字读自哪个文件")}</summary><small><Path>{`${data.sourcePath}/lists/${list.day}`}</Path></small></details>
          </>
        ) : null}
      </div>
    </section>
  );
}

/** What each group of inputs gave each learner for one stock; each learner in its own unit, and never summed across. */
function Contributions({ day, row }: { day: string; row: ListedStock }): JSX.Element {
  const answer = useApi<Contribution[]>(["evening-contributions", day, row.symbol], `/factors/evening-list/contributions?day=${day}&symbol=${row.symbol}`);
  if (answer.error) return <StateView state="error" title={t("读不到这只股票的贡献")} detail={answer.error.message} />;
  if (!answer.data) return <p>{t("正在读取。")}</p>;
  const found = answer.data.data;
  const groups = Object.keys(GROUP_NAMES).filter((id) => found.some(({ groupId }) => groupId === id));
  groups.push(...new Set(found.map(({ groupId }) => groupId).filter((id) => !(id in GROUP_NAMES))));
  const value = (groupId: string, learner: Learner): string => {
    const hit = found.find((one) => one.groupId === groupId && one.learner === learner);
    return hit ? `${hit.contribution > 0 ? "+" : ""}${formatNumber(hit.contribution, 4)}` : "—";
  };
  return (
    <div className="evening-parts" id={partsId(row.symbol)}>
      <p><strong>{t("{0} 的分数从哪里来（各组输入对每种方法的贡献）", row.name ?? row.symbol)}</strong></p>
      <DataTable
        label={t("各组输入对每种方法的贡献")} rows={groups} rowKey={(id) => id}
        columns={[
          { header: t("输入的组"), cell: (id) => GROUP_NAMES[id] ?? id },
          ...LEARNERS.map(({ id: learner, name }) => ({ header: name, numeric: true, cell: (id: string) => value(id, learner) })),
        ]}
      />
      <dl className="evening-meanings">{LEARNERS.map(({ id, name, meaning }) => <div key={id}><dt>{name}</dt><dd>{meaning}</dd></div>)}</dl>
      <p className="atlas-note">{t("“—”表示这种方法不读这一组。每种方法有自己的单位，分数是按名次而不是按这些输出合成的，所以各列不能相加，也不能互相比大小。")}</p>
    </div>
  );
}

const ORDERS = {
  place: { label: t("名次"), by: (a: ListedStock, b: ListedStock) => a.place - b.place },
  symbol: { label: t("股票代码"), by: (a: ListedStock, b: ListedStock) => a.symbol.localeCompare(b.symbol) },
  industry: { label: t("行业"), by: (a: ListedStock, b: ListedStock) => industryOf(a).localeCompare(industryOf(b)) || a.place - b.place },
  size: { label: t("大小"), by: (a: ListedStock, b: ListedStock) => sizeAt(a) - sizeAt(b) || a.place - b.place },
  fresh: { label: t("新进的在前"), by: (a: ListedStock, b: ListedStock) => Number(b.isNew) - Number(a.isNew) || a.place - b.place },
  ...Object.fromEntries(LEARNERS.map(({ id, name }) => [id, { label: name, by: (a: ListedStock, b: ListedStock) => b.ranks[id] - a.ranks[id] || a.place - b.place }])) as Record<Learner, { label: string; by: (a: ListedStock, b: ListedStock) => number }>,
};
function sizeAt({ sizeThird }: ListedStock): number { return sizeThird === null ? 3 : ["small", "middle", "large"].indexOf(sizeThird); }

function Stocks({ list }: { list: Listed }): JSX.Element {
  const [needle, setNeedle] = useState("");
  const [industry, setIndustry] = useState("");
  const [order, setOrder] = useState<keyof typeof ORDERS>("place");
  const [open, setOpen] = useState<string | null>(null);
  const counts = new Map<string, number>();
  for (const row of list.rows) counts.set(industryOf(row), (counts.get(industryOf(row)) ?? 0) + 1);
  const industries = [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  const sought = needle.trim().toLowerCase();
  const shown = list.rows.filter((row) => (!industry || industryOf(row) === industry) && (!sought || `${row.symbol} ${row.name ?? ""}`.toLowerCase().includes(sought))).sort(ORDERS[order].by);
  const ranked = LEARNERS.map(({ id, name }) => ({ header: name, numeric: true, cell: (row: ListedStock) => top(row.ranks[id]) }));
  return (
    <>
      <section className="atlas-surface" aria-labelledby="evening-stocks-title">
        <header className="atlas-surface-header"><h2 id="evening-stocks-title">{t("名单上的股票")}</h2></header>
        <div className="atlas-surface-body">
          <p>{t("这不是分数最高的那些股票：名单上各行业、各市值大小的比例要贴近全市场，上一份名单上的股票还有加分。")}</p>
          <p className="atlas-note">{t("名次是在当晚打分的全部股票里排的。四列“前 x%”是各方法单独给它的位置：前 1% 表示排在最靠前。")}</p>
          <div className="atlas-form">
            <Field label={t("查找股票")}>{(control) => <input {...control} type="search" value={needle} placeholder={t("名字或代码")} onChange={(event) => setNeedle(event.target.value)} />}</Field>
            <Field label={t("行业")}>{(control) => <select {...control} value={industry} onChange={(event) => setIndustry(event.target.value)}><option value="">{t("全部行业")}</option>{industries.map(([name, count]) => <option key={name} value={name}>{t("{0}（{1}）", name, count)}</option>)}</select>}</Field>
            <Field label={t("排序")}>{(control) => <select {...control} value={order} onChange={(event) => setOrder(event.target.value as keyof typeof ORDERS)}>{Object.entries(ORDERS).map(([id, { label }]) => <option key={id} value={id}>{label}</option>)}</select>}</Field>
          </div>
          <p role="status">{t("显示 {0} 只，名单共 {1} 只。", shown.length, list.rows.length)}</p>
        </div>
        {shown.length ? (
          <DataTable
            label={t("名单上的股票")} rows={shown} rowKey={({ symbol }) => symbol} height="page"
            below={(row) => (open === row.symbol ? <Contributions day={list.day} row={row} /> : null)}
            columns={[
              {
                header: t("股票"), cell: (row) => (
                  <>
                    <Link className="ops-link" to={`/stock-replay?symbol=${row.symbol}`}>{row.name ?? row.symbol}</Link>
                    <small>{row.symbol}</small>
                    <button type="button" className="atlas-action" aria-expanded={open === row.symbol} aria-controls={open === row.symbol ? partsId(row.symbol) : undefined}
                      aria-label={open === row.symbol ? t("收起分数构成：{0}", row.name ?? row.symbol) : t("分数构成：{0}", row.name ?? row.symbol)}
                      onClick={() => setOpen(open === row.symbol ? null : row.symbol)}>{open === row.symbol ? t("收起分数构成") : t("分数构成")}</button>
                  </>
                ),
              },
              { header: t("名次"), numeric: true, fact: true, cell: ({ place }) => place },
              { header: t("分数"), numeric: true, minor: true, cell: ({ score }) => formatNumber(score, 3) },
              { header: t("行业"), cell: industryOf },
              { header: t("大小"), minor: true, cell: ({ sizeThird }) => (sizeThird ? SIZES[sizeThird] : t("没有记录")) },
              ...ranked,
              { header: t("新进"), short: true, cell: ({ isNew }) => (list.before === null ? "—" : isNew ? <span className="atlas-chip">{t("新进")}</span> : "") },
            ]}
          />
        ) : <p className="atlas-surface-body">{t("没有符合的股票。")}</p>}
      </section>
      <section className="atlas-surface" aria-labelledby="evening-industries-title">
        <header className="atlas-surface-header"><h2 id="evening-industries-title">{t("各行业有几只")}</h2></header>
        <DataTable label={t("各行业有几只")} rows={industries} rowKey={([name]) => name} cards={false}
          columns={[{ header: t("行业"), cell: ([name]) => name }, { header: t("只数"), numeric: true, cell: ([, count]) => count }]} />
      </section>
    </>
  );
}

/** The third view of the factor lab: the hybrid's list of an evening. No price, return or hit rate stands on it, and nothing leads to an order. */
export function EveningListView(): JSX.Element {
  const [search, setSearch] = useSearchParams();
  const day = search.get("day") ?? undefined;
  const answer = useEveningList(day);
  const data = answer.data?.data;
  const latest = (): void => setSearch({ view: "list" });
  return (
    <div className="atlas-stack">
      {data?.state === "noResult" ? null : <Verdict />}
      {answer.error ? (
        <>
          <StateView state="error" title={day ? t("读不到 {0} 的名单", day) : t("读不到晚间名单")} detail={answer.error.message} />
          {day ? <button type="button" className="atlas-action" onClick={latest}>{t("看最新一份")}</button> : null}
        </>
      ) : !data ? <StateView state="loading" /> : (
        <>
          {data.days.length > 1 || day && data.broken ? (
            <Field label={t("看哪一天的名单")}>{(control) => (
              <select {...control} value={day ?? data.list?.day ?? data.days[0]} onChange={(event) => setSearch(event.target.value === data.days[0] ? { view: "list" } : { view: "list", day: event.target.value })}>
                {data.days.map((one) => <option key={one} value={one}>{one}</option>)}
              </select>
            )}</Field>
          ) : null}
          <Summary data={data} />
          {data.list ? <Stocks key={data.list.day} list={data.list} /> : null}
        </>
      )}
    </div>
  );
}
