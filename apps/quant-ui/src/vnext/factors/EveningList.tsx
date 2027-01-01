import { ArrowRight } from "@phosphor-icons/react";
import { useState, type ReactNode } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useRegister } from "../../api/register";
import type { Contribution, EveningList, Learner, ListedStock } from "../../api/types";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { formatNumber } from "../../utils/format";
import { points } from "../dashboard/GoalInterval";
import { StandingChip } from "../research/standing";
import { Limits } from "../runs/ResearchQuestions";
import { DataTable } from "../workbench/DataTable";
import { Field } from "../workbench/fields";
import { Path } from "../workbench/parts";
import { brokenLine, eveningLine, said, useEveningList, type EveningWords } from "./eveningState";
import { doNotQuoteAlone, goalLine, moreOrLess } from "./judged";
import { MODEL, useModelResult } from "./modelState";
import { FOR_ALL, topSentence } from "./ruleFour";
import { t } from "../../i18n";

type Listed = NonNullable<EveningList["list"]>;

const LEARNERS: Array<{ id: Learner; name: string; meaning: string }> = [
  { id: "ridge", name: t("岭回归"), meaning: t("精确的：每个数乘上它的系数，按组加起来。各组相加就是岭回归的输出。") },
  { id: "trees", name: "LightGBM", meaning: t("决策树自带的分账办法（SHAP 值：把树的输出按用到的数分给各组），按组加起来。连同“对所有股票都一样”的一行，相加就是它的输出。") },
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

/** The verdict of the one registered test and what holds it back, from where the page of the model and the start page have them; nothing
 * typed a second time. The figures are the test's, whichever model made a list. */
function Verdict(): JSX.Element {
  const answer = useModelResult();
  const register = useRegister();
  const result = answer.data?.data;
  const limits = register.data?.data?.questions?.find(({ id }) => id === MODEL)?.limits;
  const unmet = result?.state === "published" && result.verdict === "EFFECTIVE" ? result.conditions.filter(({ passed }) => passed !== true) : [];
  const span = result?.state === "published" && result.start && result.end ? t("登记检验的结论（检验区间 {0} 至 {1}）", result.start, result.end) : t("登记检验的结论");
  return (
    <section className="atlas-surface" data-rail="warning" aria-labelledby="evening-verdict-title">
      <header className="atlas-surface-header"><h2 id="evening-verdict-title">{span}</h2></header>
      {/* on a wide pane the limits stand beside the result, so that the list begins on the first screen */}
      <div className="evening-result">
      <div className="atlas-surface-body">
        {answer.error ? <p><strong>{t("读不到检验结论。")}</strong></p>
          : answer.data === undefined ? <p>{t("正在读取。")}</p>
            : !result ? <p><strong>{t("还没有发布的检验结论。")}</strong></p>
              : result.state === "unreadable" ? <p><strong>{t("发布的结果读不了或被改过，不显示任何数字。")}</strong>{" "}<Path>{result.sourcePath}</Path></p>
                : (
                  <>
                    <p><strong>{goalLine(result.conditions)}</strong></p>
                    <p><StandingChip result={{ standing: result.standing, standingReasons: result.standingReasons, preregistration: { inconclusive: result.inconclusive } }} />{" "}
                      {t("扣除成本后每年比等权组合{0}（95% 区间 {1} 到 {2}）。", moreOrLess(result.excess.point), points(result.excess.low), points(result.excess.high))}</p>
                    <p><strong>{topSentence(result)}</strong></p>
                  </>
                )}
        <p>{FOR_ALL}</p>
        {unmet.length ? <ul className="reason-list">{unmet.map(({ id, label, passed, measured }) => <li key={id}>{label}{t("：")}{t("{0}（{1}）", passed === null ? t("无法判定") : t("没有达到"), measured ?? t("没有记录"))}</li>)}</ul> : null}
        {result?.state === "published" && doNotQuoteAlone(result) ? <p><strong>{doNotQuoteAlone(result)}</strong></p> : null}
        <p><Link className="ops-link" to="/factors?view=model">{t("看输入与结果")}<ArrowRight size={12} aria-hidden="true" /></Link></p>
      </div>
      {result?.state === "published" && limits?.length ? <div className="atlas-surface-body"><h3>{t("登记写明的限制")}</h3><Limits limits={limits} /></div> : null}
      </div>
    </section>
  );
}

function Sentences({ title, sentences }: { title: string; sentences: string[] }): JSX.Element | null {
  return sentences.length ? <><h3>{title}</h3><ul className="reason-list">{sentences.map((one) => <li key={one}>{one}</li>)}</ul></> : null;
}

/** What the list is, before anything about it. */
function Intro({ data, coming }: { data: EveningList; coming: string }): JSX.Element {
  const names = data.list?.rows.length;
  return (
    <section className="atlas-surface" aria-label={t("这份名单是什么")}>
      <div className="atlas-surface-body">
        <p>{names ? t("每五个交易日的晚上，模型给能买的股票打分，选出 {0} 只：各行业和大中小市值的比例贴近全市场，上一份名单上的股票有加分，所以不是分数最高的那些。", names)
          : t("每五个交易日的晚上，模型给能买的股票打分，选出一批：各行业和大中小市值的比例贴近全市场，上一份名单上的股票有加分，所以不是分数最高的那些。")}</p>
        <p><strong>{t("这是研究记录，只看，不下单。")}</strong>{coming ? <>{" "}<span>{coming}</span></> : null}</p>
      </div>
    </section>
  );
}

/** What the owner asks first: how many, how many new, and what has to be marked. */
function About({ data, words, older }: { data: EveningList; words: EveningWords; older: boolean }): JSX.Element {
  const { list } = data;
  const broken = brokenLine(data.broken);
  const fresh = list?.rows.filter(({ isNew }) => isNew).length ?? 0;
  const inList = new Set(list?.said.map(said));
  inList.delete(FOR_ALL);
  return (
    <>
      {broken ? <p role="alert"><strong>{broken}</strong>{" "}<Path>{data.sourcePath}</Path></p> : null}
      {list ? (
        <p><strong>{list.before === null ? t("{0} 只股票。这是第一份名单，没有上一份可比。", list.rows.length) : t("{0} 只股票，其中 {1} 只是新进的（{2} 的名单上没有）。", list.rows.length, fresh, list.before)}</strong></p>
      ) : null}
      {!older && words.now ? <p role="status">{words.now}</p> : null}
      {!older && words.why.length ? <ul className="reason-list">{words.why.map((one) => <li key={one}>{one}</li>)}</ul> : null}
      {list ? (
        <>
          {list.marks.length ? <Sentences title={t("看这份名单要记住")} sentences={list.marks.map(said)} /> : <p>{t("这份名单没有要特别标明的事。")}</p>}
          <Sentences title={t("缺的数据（不影响这份名单）")} sentences={list.told.map(said)} />
          <Sentences title={t("其他说明")} sentences={[...inList]} />
          {older ? null : <Sentences title={t("这一晚还要知道的")} sentences={words.also} />}
          {list.scored === null ? null : <p className="atlas-note">{t("当晚打分 {0} 只股票。", list.scored)}</p>}
          <details><summary>{t("这些数字读自哪个文件夹")}</summary><small><Path>{`${data.sourcePath}/lists/${list.day}`}</Path></small></details>
        </>
      ) : null}
    </>
  );
}

/** What each group of inputs gave each learner for one stock; each learner in its own unit, and never summed across. */
function Contributions({ day, row, close }: { day: string; row: ListedStock; close: () => void }): JSX.Element {
  const answer = useApi<Contribution[]>(["evening-contributions", day, row.symbol], `/factors/evening-list/contributions?day=${day}&symbol=${row.symbol}`);
  const name = row.name ?? row.symbol;
  const box = (inside: ReactNode): JSX.Element => (
    <section className="evening-parts" id={partsId(row.symbol)} aria-labelledby={`${partsId(row.symbol)}-title`}>
      <h3 id={`${partsId(row.symbol)}-title`}>{t("{0}（{1}）的分数构成", name, row.symbol)}</h3>
      {inside}
      <button type="button" className="atlas-action" aria-label={t("收起分数构成：{0}", name)} onClick={close}>{t("收起分数构成")}</button>
    </section>
  );
  if (answer.error) return box(<StateView state="error" title={t("读不到这只股票的贡献")} detail={answer.error.message} />);
  if (!answer.data) return box(<p>{t("正在读取。")}</p>);
  const found = answer.data.data;
  const groups = Object.keys(GROUP_NAMES).filter((id) => found.some(({ groupId }) => groupId === id));
  groups.push(...new Set(found.map(({ groupId }) => groupId).filter((id) => !(id in GROUP_NAMES))));
  const value = (groupId: string, learner: Learner): string => {
    const hit = found.find((one) => one.groupId === groupId && one.learner === learner);
    return hit ? `${hit.contribution > 0 ? "+" : ""}${formatNumber(hit.contribution, 4)}` : "—";
  };
  return box(
    <>
      <p>{t("分数 {0}。各方法单独给它的位置：{1}。", formatNumber(row.score, 3), LEARNERS.map(({ id, name: learner }) => t("{0} {1}", learner, top(row.ranks[id]))).join(t("；")))}</p>
      <DataTable
        label={t("各组输入对每种方法的贡献")} rows={groups} rowKey={(id) => id} cards={false}
        columns={[
          { header: t("输入的组"), cell: (id) => GROUP_NAMES[id] ?? id },
          ...LEARNERS.map(({ id: learner, name: header }) => ({ header, numeric: true, cell: (id: string) => value(id, learner) })),
        ]}
      />
      <dl className="evening-meanings">{LEARNERS.map(({ id, name: learner, meaning }) => <div key={id}><dt>{learner}</dt><dd>{meaning}</dd></div>)}</dl>
      <p className="atlas-note">{t("表里是各组输入对每种方法的输出的贡献。“—”表示这种方法不读这一组。每种方法有自己的单位，分数是按名次而不是按这些输出合成的，所以各列不能相加，也不能互相比大小。")}</p>
    </>,
  );
}

const ORDERS = {
  place: { label: t("名次"), by: (a: ListedStock, b: ListedStock) => a.place - b.place },
  symbol: { label: t("股票代码"), by: (a: ListedStock, b: ListedStock) => a.symbol.localeCompare(b.symbol) },
  industry: { label: t("行业"), by: (a: ListedStock, b: ListedStock) => industryOf(a).localeCompare(industryOf(b)) || a.place - b.place },
  size: { label: t("市值（小的在前）"), by: (a: ListedStock, b: ListedStock) => sizeAt(a) - sizeAt(b) || a.place - b.place },
  fresh: { label: t("新进的在前"), by: (a: ListedStock, b: ListedStock) => Number(b.isNew) - Number(a.isNew) || a.place - b.place },
  ...Object.fromEntries(LEARNERS.map(({ id, name }) => [id, { label: name, by: (a: ListedStock, b: ListedStock) => b.ranks[id] - a.ranks[id] || a.place - b.place }])) as Record<Learner, { label: string; by: (a: ListedStock, b: ListedStock) => number }>,
};
function sizeAt({ sizeThird }: ListedStock): number { return sizeThird === null ? 3 : ["small", "middle", "large"].indexOf(sizeThird); }

/** So many rows at first, and so many more at each press: on a phone 250 cards are a very long way. */
const MORE = 50;
const openId = (symbol: string): string => `evening-open-${symbol}`;

/** The list itself. Its heading and its controls come first, so that they are seen at once; what is to be known of it follows, above the rows. */
function Stocks({ list, chooser, about }: { list: Listed; chooser: ReactNode; about: ReactNode }): JSX.Element {
  // what was sought stands in the address, as the day does, so that Back from a stock brings the same view; no history entry for it
  const [search, setSearch] = useSearchParams();
  const put = (changes: Record<string, string>): void => {
    const next = new URLSearchParams(search);
    for (const [key, value] of Object.entries(changes)) if (value) next.set(key, value); else next.delete(key);
    setSearch(next, { replace: true });
  };
  const [needle, setNeedle] = useState(search.get("find") ?? "");
  const industry = search.get("industry") ?? "";
  const asked = search.get("order") ?? "";
  const order = (asked in ORDERS ? asked : "place") as keyof typeof ORDERS;
  const most = Math.max(MORE, Number(search.get("shown")) || MORE);
  const [open, setOpen] = useState<string | null>(null);
  const counts = new Map<string, number>();
  for (const row of list.rows) counts.set(industryOf(row), (counts.get(industryOf(row)) ?? 0) + 1);
  const industries = [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  const sought = needle.trim().toLowerCase();
  const found = list.rows.filter((row) => (!industry || industryOf(row) === industry) && (!sought || `${row.symbol} ${row.name ?? ""}`.toLowerCase().includes(sought))).sort(ORDERS[order].by);
  const shown = found.slice(0, most);
  const ranked = LEARNERS.map(({ id, name }) => ({ header: name, numeric: true, cell: (row: ListedStock) => top(row.ranks[id]) }));
  const size = ({ sizeThird }: ListedStock): string => (sizeThird ? SIZES[sizeThird] : t("没有记录"));
  const link = (row: ListedStock): JSX.Element => <Link className="ops-link" to={`/stock-replay?symbol=${row.symbol}`}>{row.name ?? row.symbol}</Link>;
  const fresh = (row: ListedStock): JSX.Element | string => (list.before === null ? "—" : row.isNew ? <span className="atlas-chip">{t("新进")}</span> : "");
  const toggle = (row: ListedStock): JSX.Element => {
    const opened = open === row.symbol;
    return (
      <button type="button" id={openId(row.symbol)} className="atlas-action evening-open" aria-expanded={opened} aria-controls={opened ? partsId(row.symbol) : undefined}
        aria-label={opened ? t("收起分数构成：{0}", row.name ?? row.symbol) : t("分数构成：{0}", row.name ?? row.symbol)}
        onClick={() => setOpen(opened ? null : row.symbol)}>{opened ? t("收起分数构成") : t("分数构成")}</button>
    );
  };
  /** From the button at the foot of the box, back to the row it was opened from. */
  const close = (symbol: string): void => { setOpen(null); document.getElementById(openId(symbol))?.focus(); };
  return (
    <section className="atlas-surface evening-stocks" aria-labelledby="evening-stocks-title">
      <header className="atlas-surface-header"><h2 id="evening-stocks-title">{t("{0} 晚上的名单", list.day)}</h2></header>
      <div className="atlas-surface-body">
        <div className="atlas-form">
          {chooser}
          <Field label={t("查找股票")}>{(control) => <input {...control} type="search" value={needle} placeholder={t("名字或代码")} onChange={(event) => { setNeedle(event.target.value); put({ find: event.target.value, shown: "" }); }} />}</Field>
          <Field label={t("行业")}>{(control) => <select {...control} value={industry} onChange={(event) => put({ industry: event.target.value, shown: "" })}><option value="">{t("全部行业")}</option>{industries.map(([name, count]) => <option key={name} value={name}>{t("{0}（{1}）", name, count)}</option>)}</select>}</Field>
          <Field label={t("排序")}>{(control) => <select {...control} value={order} onChange={(event) => put({ order: event.target.value === "place" ? "" : event.target.value, shown: "" })}>{Object.entries(ORDERS).map(([id, { label }]) => <option key={id} value={id}>{label}</option>)}</select>}</Field>
        </div>
        <p role="status">{shown.length < found.length ? t("显示 {0} 只，符合的有 {1} 只，名单共 {2} 只。", shown.length, found.length, list.rows.length) : t("显示 {0} 只，名单共 {1} 只。", shown.length, list.rows.length)}</p>
        {about}
        <p className="atlas-note">{t("分数：四种方法给出的名次的平均，在 −0.5 到 0.5 之间，越高越好；只能在同一晚的股票之间比较。名次和“前 x%”是在当晚打分的全部股票里排的，前 1% 最靠前。")}</p>
        <p className="atlas-note">{t("市值：小、中、大是把当晚能买的股票按总市值（总股本乘收盘价）从小到大分成三等份。")}</p>
      </div>
      {shown.length ? (
        <DataTable
          label={t("名单上的股票")} rows={shown} rowKey={({ symbol }) => symbol} height="free"
          below={(row) => (open === row.symbol ? <Contributions day={list.day} row={row} close={() => close(row.symbol)} /> : null)}
          card={(row) => (
            <div className="evening-card">
              <p>{link(row)} <code>{row.symbol}</code> {row.isNew && list.before !== null ? fresh(row) : null}</p>
              <p>{[t("第 {0} 名", row.place), t("分数 {0}", formatNumber(row.score, 3)), industryOf(row), t("市值{0}", size(row))].join(" · ")}</p>
              {toggle(row)}
            </div>
          )}
          columns={[
            { header: t("股票名称"), short: true, cell: (row) => <span className="evening-name">{link(row)}<code>{row.symbol}</code></span> },
            { header: t("分数构成"), short: true, cell: toggle },
            { header: t("名次"), numeric: true, fact: true, cell: ({ place }) => place },
            { header: t("分数"), numeric: true, cell: ({ score }) => formatNumber(score, 3) },
            { header: t("行业"), short: true, cell: industryOf },
            { header: t("市值"), short: true, cell: size },
            ...ranked,
            { header: t("新进"), short: true, cell: fresh },
          ]}
        />
      ) : <p className="atlas-surface-body">{t("没有符合的股票。")}</p>}
      {shown.length < found.length ? (
        <div className="atlas-surface-body"><button type="button" className="atlas-action" onClick={() => put({ shown: String(most + MORE) })}>{t("再显示 {0} 只", Math.min(MORE, found.length - shown.length))}</button></div>
      ) : null}
    </section>
  );
}

/** The third view of the factor lab: the hybrid's list of an evening. No price, return or hit rate stands on it, and nothing leads to an order. */
export function EveningListView(): JSX.Element {
  const [search, setSearch] = useSearchParams();
  const day = search.get("day") ?? undefined;
  const answer = useEveningList(day);
  const data = answer.data?.data;
  const latest = (): void => setSearch({ view: "list" });
  const days = data ? [...data.days, ...data.void].sort().reverse() : [];
  const words = data ? eveningLine(data, true) : null;
  /** A list of an earlier day, chosen by hand: nothing on the page speaks of tonight then. */
  const older = Boolean(data?.list && !data.voided && data.days.length && data.list.day !== data.days[0]);
  const notice = older ? [t("这是 {0} 的旧名单，最新一份是 {1}。", data?.list?.day ?? "", data?.days[0] ?? "")] : words?.notice ?? [];
  const chooser = data && (days.length > 1 || day && data.broken && days.length) ? (
    <Field label={t("看哪一天的名单")}>{(control) => (
      <select {...control} value={day ?? data.voided?.day ?? data.list?.day ?? days[0]} onChange={(event) => setSearch(event.target.value === days[0] ? { view: "list" } : { view: "list", day: event.target.value })}>
        {days.map((one) => <option key={one} value={one}>{data.void.includes(one) ? t("{0}（已作废）", one) : one}</option>)}
      </select>
    )}</Field>
  ) : null;
  return (
    <div className="atlas-stack evening-view">
      {notice.length ? (
        <section className="atlas-surface" data-rail="warning" role="status" aria-label={t("先看这里")}>
          <div className="atlas-surface-body">
            {notice.map((one, at) => <p key={one}>{at === 0 ? <strong>{one}</strong> : one}</p>)}
            {older ? <p><button type="button" className="atlas-action" onClick={latest}>{t("看最新一份")}</button></p> : null}
          </div>
        </section>
      ) : null}
      {data && data.state !== "noResult" && words ? <Intro data={data} coming={older ? "" : words.coming} /> : null}
      {data?.state === "noResult" ? null : <Verdict />}
      {answer.error ? (
        <>
          <StateView state="error" title={day ? t("读不到 {0} 的名单", day) : t("读不到晚间名单")} detail={answer.error.message} />
          {day ? <button type="button" className="atlas-action" onClick={latest}>{t("看最新一份")}</button> : null}
        </>
      ) : !data || !words ? <StateView state="loading" /> : (
        data.list ? <Stocks key={data.list.day} list={data.list} chooser={chooser} about={<About data={data} words={words} older={older} />} /> : (
          <>
            {chooser}
            <section className="atlas-surface" aria-labelledby="evening-summary-title">
              <header className="atlas-surface-header"><h2 id="evening-summary-title">{t("晚间名单")}</h2></header>
              <div className="atlas-surface-body"><About data={data} words={words} older={older} /></div>
            </section>
          </>
        )
      )}
    </div>
  );
}
