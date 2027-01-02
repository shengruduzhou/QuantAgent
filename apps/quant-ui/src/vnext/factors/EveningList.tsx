import { ArrowRight } from "@phosphor-icons/react";
import { Fragment, useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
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
import { brokenLine, eveningLine, said, shownIsOld, useEveningList, type EveningWords } from "./eveningState";
import { doNotQuoteAlone, goalLine, moreOrLess } from "./judged";
import { MODEL, useModelResult } from "./modelState";
import { FOR_ALL, LEARNT, MODEL_AGE, ON_PARTS, ROUNDING, topSentence } from "./ruleFour";
import { gap, t } from "../../i18n";

type Listed = NonNullable<EveningList["list"]>;

const LEARNERS: Array<{ id: Learner; name: string; meaning: string }> = [
  { id: "ridge", name: t("岭回归"), meaning: t("精确的：每个数乘上它的系数，按组加起来。各组相加就是岭回归的输出。") },
  { id: "trees", name: "LightGBM", meaning: t("决策树自带的分账办法：把树的输出按用到的数分给各组，按组加起来。连同“对所有股票都一样”的一行，相加就是它的输出。") },
  { id: "small", name: t("前馈网络"), meaning: t("现在的输出，减去把这一组全部换成 0 时的输出。各组不必加成任何数。对公司和价格的数，0 是中间值；对缺数标记和市场状态，0 也只是中间值，不代表什么都不知道。") },
  { id: "gru", name: "GRU", meaning: t("它只读最近 60 天的价量走势：现在的输出，减去不给它看走势时的输出。") },
];
const GROUP_NAMES: Record<string, string> = {
  company: t("公司财报"), published: t("公开研究里的价量与风险指标"), intraday: t("日内成交"), flows: t("资金与持有人"), own: t("自己的因子"),
  market: t("市场状态"), flags: t("缺数标记"), path: t("最近 60 天的价量走势"), same: t("对所有股票都一样的部分"),
};
const partsId = (symbol: string): string => `evening-parts-${symbol}`;
const SIZES = { small: t("小"), middle: t("中"), large: t("大") };
/** The rows that are no group of inputs: never named as what moved a stock. */
const NO_GROUP = new Set(["same"]);

/** Its place among the scored stocks of that evening, as a share from the top. */
export const topShare = (rank: number): number => Math.max(1, Math.ceil(Math.round((0.5 - rank) * 10000) / 100));
const top = (rank: number): string => t("前 {0}%", String(topShare(rank)));
const industryOf = (row: ListedStock): string => row.industry ?? t("没有记录");

/** The verdict of the one registered test and what holds it back, from where the page of the model and the start page have them; nothing
 * typed a second time. The figures are the test's, whichever model made a list. Short, so that the list is seen under it: the register's
 * limits are one press away. */
function Verdict(): JSX.Element {
  const answer = useModelResult();
  const register = useRegister();
  const result = answer.data?.data;
  const limits = register.data?.data?.questions?.find(({ id }) => id === MODEL)?.limits;
  const unmet = result?.state === "published" && result.verdict === "EFFECTIVE" ? result.conditions.filter(({ passed }) => passed !== true) : [];
  const span = result?.state === "published" && result.start && result.end ? t("登记检验的结论（检验区间 {0} 至 {1}）", result.start, result.end) : t("登记检验的结论");
  const later = register.data?.data?.questions?.find(({ id }) => id === MODEL)?.later;
  // one or two missed conditions stand in the line itself; more of them, or one nobody could judge, stay a list
  const inLine = result?.state === "published" && unmet.length > 0 && unmet.length <= 2 && unmet.every(({ passed }) => passed === false);
  const missed = unmet.map(({ label, measured }) => t("{0}（{1}）", label, measured ?? t("没有记录"))).join(t("；"));
  const heading = <h2 id="evening-verdict-title">{span}</h2>;
  return (
    <section className="atlas-surface" data-rail="warning" aria-labelledby="evening-verdict-title">
      <div className="atlas-surface-body evening-result">
        {answer.error ? <>{heading}<p><strong>{t("读不到检验结论。")}</strong></p></>
          : answer.data === undefined ? <>{heading}<p>{t("正在读取。")}</p></>
            : !result ? <>{heading}<p><strong>{t("还没有发布的检验结论。")}</strong></p></>
              : result.state === "unreadable" ? <>{heading}<p><strong>{t("发布的结果读不了或被改过，不显示任何数字。")}</strong>{" "}<Path>{result.sourcePath}</Path></p></>
                : (
                  <>
                    <p><strong>{topSentence(result)}</strong></p>
                    <div className="evening-first">
                      {heading}
                      <strong>{inLine ? t("目标没有达到：{0} 项条件里有 {1} 项没有达到：{2}。", result.conditions.length, unmet.length, missed) : goalLine(result.conditions)}</strong>{gap}
                      <StandingChip result={{ standing: result.standing, standingReasons: result.standingReasons, preregistration: { inconclusive: result.inconclusive } }} />{" "}
                      {t("扣除成本后每年比等权组合{0}（95% 区间 {1} 到 {2}）。", moreOrLess(result.excess.point), points(result.excess.low), points(result.excess.high))}
                    </div>
                  </>
                )}
        {unmet.length && !inLine ? <ul className="reason-list">{unmet.map(({ id, label, passed, measured }) => <li key={id}>{label}{t("：")}{t("{0}（{1}）", passed === null ? t("无法判定") : t("没有达到"), measured ?? t("没有记录"))}</li>)}</ul> : null}
        {result?.state === "published" && doNotQuoteAlone(result) ? <p><strong>{doNotQuoteAlone(result)}</strong></p> : null}
        <p>{FOR_ALL}</p>
        <div className="evening-more">
          {result?.state === "published" && limits?.length ? (
            <details>
              <summary>{later ? t("登记写明的限制（{0} 条）；审计估计（不是检验）：以后更可能每年多 {1} 至 {2} 个百分点", limits.length, later.low, later.high) : t("登记写明的限制（{0} 条）", limits.length)}</summary>
              <Limits limits={limits} />
            </details>
          ) : null}
          <Link className="ops-link" to="/factors?view=model">{t("看输入与结果")}<ArrowRight size={12} aria-hidden="true" /></Link>
        </div>
      </div>
    </section>
  );
}

function Sentences({ title, sentences }: { title: string; sentences: string[] }): JSX.Element | null {
  return sentences.length ? <><h3>{title}</h3><ul className="reason-list">{sentences.map((one) => <li key={one}>{one}</li>)}</ul></> : null;
}

/** That nothing comes of it, when the next list is planned, and what the command is doing or finds wrong. */
function Lead({ data, words, byHand }: { data: EveningList; words: EveningWords; byHand: boolean }): JSX.Element {
  const broken = brokenLine(data.broken);
  return (
    <section className="evening-lead" aria-label={t("这份名单是什么")}>
      <p><strong>{t("这是研究记录，不投入资金。")}</strong>{gap}{t("模型每五个交易日选一次股票：得分高的优先，但各行业和大中小市值的比例贴近全市场，上一份名单里的股票有加分，所以选出的不是单纯得分最高的那些。")}{!byHand && words.coming ? <>{gap}<span>{words.coming}</span></> : null}</p>
      {broken ? <p role="alert"><strong>{broken}</strong>{" "}<Path>{data.sourcePath}</Path></p> : null}
      {!byHand && words.now ? <p role="status">{words.now}</p> : null}
      {!byHand && words.why.length ? <ul className="reason-list">{words.why.map((one) => <li key={one}>{one}</li>)}</ul> : null}
    </section>
  );
}

/** Above the table: what its columns say. */
function HowToRead({ list }: { list: Listed }): JSX.Element {
  return (
    <details className="evening-notes">
      <summary>{t("怎样读这张表")}</summary>
      <p>{t("分数：四种方法给出的名次的平均，在 −0.5 到 0.5 之间，越高，名次越靠前；只能在同一晚的股票之间比较。")}</p>
      <p>{t("名次和“前 x%”：在当晚打分的全部股票里排的，前 1% 最靠前。")}</p>
      <p>{t("市值档：小、中、大是把当晚能买的股票按总市值（总股本乘收盘价）从小到大分成三等份。")}</p>
      {list.before === null ? null : <><p>{t("新进：{0} 的名单上没有。", list.before)}</p><p>{t("保留：上一份名单里的股票，今晚除权除息数字没能核对清楚，模型没有打分，照旧留着，排在最后。")}</p></>}
      <p>{t("岭回归：把各个数乘上系数再相加的线性方法；LightGBM：许多棵决策树；前馈网络：小型神经网络；GRU：只读最近 60 天走势的神经网络。四种方法各排一次名次，分数是四个名次的平均。")}</p>
    </details>
  );
}

/** Below the table: what belongs to that evening and not to every list. */
function EveningNotes({ data, also }: { data: EveningList; also: string[] }): JSX.Element | null {
  const { list } = data;
  if (!list) return null;
  // what the page says at a fixed place is not said again among the program's notes; found by the Chinese words. The first of these
  // is the sentence that the program wrote with every list before the fixed words.
  const fixed = [t("不是交易建议，不进入任何下单程序；贡献是模型的算术来源，不是原因，也不能跨学习器相加。"), FOR_ALL, ON_PARTS, ROUNDING, ...(list.lastTraining === LEARNT ? [MODEL_AGE] : [])];
  const notes = list.said.filter((one) => !fixed.includes(t(one.zh))).map(said);
  return (
    <details className="atlas-surface-body evening-notes">
      <summary>{t("这一晚的说明")}</summary>
      <Sentences title={t("缺的数据（没有多到不能打分）")} sentences={list.told.map(said)} />
      <Sentences title={t("其他说明")} sentences={notes} />
      <Sentences title={t("这一晚还要知道的")} sentences={also} />
      {list.scored === null ? null : <p>{t("当晚打分 {0} 只股票。", list.scored)}</p>}
      <p><small>{t("这些数字读自哪个文件夹")}{t("：")}<Path>{`${data.sourcePath}/lists/${list.day}`}</Path></small></p>
    </details>
  );
}

/** What each group of inputs gave each learner for one stock; each learner in its own unit, and never summed across. */
function Contributions({ day, row, close }: { day: string; row: ListedStock; close: () => void }): JSX.Element {
  const escape = (event: KeyboardEvent): void => { if (event.key === "Escape") { event.preventDefault(); close(); } };
  const answer = useApi<Contribution[]>(["evening-contributions", day, row.symbol], `/factors/evening-list/contributions?day=${day}&symbol=${row.symbol}`);
  const name = row.name ?? row.symbol;
  const box = (inside: ReactNode): JSX.Element => (
    <section className="evening-parts" id={partsId(row.symbol)} onKeyDown={escape} aria-labelledby={`${partsId(row.symbol)}-title`}>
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
  /** The group that pushed a method's number up, or down, the most; none where no group did. */
  const most = (learner: Learner, sign: 1 | -1): string | null => {
    const hit = found.filter((one) => one.learner === learner && !NO_GROUP.has(one.groupId) && one.contribution * sign > 0).sort((a, b) => (b.contribution - a.contribution) * sign)[0];
    return hit ? GROUP_NAMES[hit.groupId] ?? hit.groupId : null;
  };
  const moved = LEARNERS.filter(({ id }) => found.some(({ learner }) => learner === id)).map(({ id, name: learner }) => {
    const [up, down] = [most(id, 1), most(id, -1)];
    return { id, text: t("{0}：{1}，{2}。", learner, up ? t("加分最多的是{0}", up) : t("没有加分的组"), down ? t("减分最多的是{0}", down) : t("没有减分的组")) };
  });
  return box(
    <>
      <p>{t("分数 {0}。各方法单独给它的位置：{1}。", formatNumber(row.score!, 3), LEARNERS.map(({ id, name: learner }) => t("{0} {1}", learner, top(row.ranks![id]))).join(t("；")))}</p>
      <p><strong>{ON_PARTS}</strong></p>
      <ul className="reason-list">{moved.map(({ id, text }) => <li key={id}>{text}</li>)}</ul>
      <DataTable
        label={t("各组输入对每种方法的贡献")} rows={groups} rowKey={(id) => id} cards={false}
        columns={[
          { header: t("输入的组"), cell: (id) => GROUP_NAMES[id] ?? id },
          ...LEARNERS.map(({ id: learner, name: header }) => ({ header, numeric: true, cell: (id: string) => value(id, learner) })),
        ]}
      />
      <p className="atlas-note">{t("表里是各组输入对每种方法的输出的贡献。“—”表示这种方法不读这一组。每种方法有自己的单位，分数是按名次而不是按这些输出合成的，所以各列也不能互相比大小。")}</p>
      {groups.includes("flags") ? <p className="atlas-note">{t("缺数标记只说明哪些输入当天没有数，这里看不出是哪几个。")}</p> : null}
      <details><summary>{t("这些数是怎么算的")}</summary>
        <dl className="evening-meanings">{LEARNERS.map(({ id, name: learner, meaning }) => <div key={id}><dt>{learner}</dt><dd>{meaning}</dd></div>)}</dl>
      </details>
    </>,
  );
}

/** A kept stock has no place and no rank: it stands after all that have, by its symbol, whatever the order. */
function byPlace(a: ListedStock, b: ListedStock): number { return (a.place ?? 0) - (b.place ?? 0) || a.symbol.localeCompare(b.symbol); }
const keptLast = (by: (a: ListedStock, b: ListedStock) => number) => (a: ListedStock, b: ListedStock): number =>
  Number(Boolean(a.kept)) - Number(Boolean(b.kept)) || (a.kept ? a.symbol.localeCompare(b.symbol) : by(a, b));

const ORDERS = {
  place: { label: t("名次"), by: byPlace },
  symbol: { label: t("股票代码"), by: (a: ListedStock, b: ListedStock) => a.symbol.localeCompare(b.symbol) },
  industry: { label: t("行业"), by: (a: ListedStock, b: ListedStock) => industryOf(a).localeCompare(industryOf(b)) || byPlace(a, b) },
  size: { label: t("市值档：小在前，档内按名次"), by: (a: ListedStock, b: ListedStock) => sizeAt(a) - sizeAt(b) || byPlace(a, b) },
  fresh: { label: t("新进的在前"), by: (a: ListedStock, b: ListedStock) => Number(b.isNew) - Number(a.isNew) || byPlace(a, b) },
  ...Object.fromEntries(LEARNERS.map(({ id, name }) => [id, { label: name, by: (a: ListedStock, b: ListedStock) => (b.ranks?.[id] ?? 0) - (a.ranks?.[id] ?? 0) || byPlace(a, b) }])) as Record<Learner, { label: string; by: (a: ListedStock, b: ListedStock) => number }>,
};
function sizeAt({ sizeThird }: ListedStock): number { return sizeThird === null ? 3 : ["small", "middle", "large"].indexOf(sizeThird); }

/** As a name or a code is typed: no spaces, no difference of case or of the width of a letter. */
const plain = (text: string): string => text.normalize("NFKC").replace(/\s+/g, "").toLowerCase();
/** ``sz000011`` is also 000011.SZ. */
function matches({ symbol, name }: ListedStock, sought: string): boolean {
  const prefixed = /^(sh|sz|bj)(\d+)$/.exec(sought);
  if (prefixed) return symbol.toLowerCase().startsWith(prefixed[2]) && symbol.toLowerCase().endsWith(`.${prefixed[1]}`);
  return plain(symbol).includes(sought) || plain(name ?? "").includes(sought);
}

/** So many rows at first, and so many more at each press: on a phone 250 cards are a very long way. */
const MORE = 50;
const openId = (symbol: string): string => `evening-open-${symbol}`;
const linkId = (symbol: string): string => `evening-stock-${symbol}`;

/** The list itself: its heading, its controls, one line of count, its marks, and then at once the stocks. The rest follows the table. */
function Stocks({ list, chooser, old, notes }: { list: Listed; chooser: ReactNode; old: boolean; notes: ReactNode }): JSX.Element {
  const first = list.before === null; // nothing is new on a first list
  // the first of the rows that a press added; it takes the focus once it is there
  const added = useRef<string | null>(null);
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
  const order = (asked in ORDERS && !(first && asked === "fresh") ? asked : "place") as keyof typeof ORDERS;
  const most = Math.max(MORE, Number(search.get("shown")) || MORE);
  const newOnly = search.get("new") === "1" && !first;
  const [open, setOpen] = useState<string | null>(null);
  // another day's list in the same box, so that the chooser keeps the focus: what was typed and opened does not stay
  const [of, setOf] = useState(list.day);
  if (of !== list.day) {
    setOf(list.day);
    setNeedle(search.get("find") ?? "");
    setOpen(null);
  }
  const counts = new Map<string, number>();
  for (const row of list.rows) counts.set(industryOf(row), (counts.get(industryOf(row)) ?? 0) + 1);
  const industries = [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  const sought = plain(needle);
  const found = list.rows.filter((row) => (!newOnly || row.isNew) && (!industry || industryOf(row) === industry) && (!sought || matches(row, sought))).sort(keptLast(ORDERS[order].by));
  const shown = found.slice(0, most);
  const ranked = LEARNERS.map(({ id, name }) => ({ header: name, numeric: true, cell: (row: ListedStock) => (row.ranks ? top(row.ranks[id]) : "—") }));
  const held = list.rows.filter(({ kept }) => kept).sort((a, b) => a.symbol.localeCompare(b.symbol));
  const keptWords = <p className="evening-kept">{t("保留：除权变动还没有查明，不是按得分选的。")}{gap}{t("它在上一份名单里。今晚它的除权除息数字没能核对清楚，模型没有给它打分，所以照旧留着；这不表示看好它。")}</p>;
  const size = ({ sizeThird }: ListedStock): string => (sizeThird ? SIZES[sizeThird] : t("没有记录"));
  const link = (row: ListedStock): JSX.Element => <Link className="ops-link" id={linkId(row.symbol)} to={`/stock-replay?symbol=${row.symbol}`}>{row.name ?? row.symbol}</Link>;
  const fresh = (row: ListedStock): JSX.Element | string => (row.isNew ? <span className="atlas-chip">{t("新进")}</span> : "");
  useEffect(() => {
    if (!added.current) return;
    const link = document.getElementById(linkId(added.current));
    if (link) { added.current = null; link.focus(); }
  });
  /** No breakdown for a kept stock: it has no score. */
  const toggle = (row: ListedStock): JSX.Element => {
    const opened = open === row.symbol;
    if (row.kept) return <span>—</span>;
    return (
      <button type="button" id={openId(row.symbol)} className="atlas-action evening-open" aria-expanded={opened} aria-controls={opened ? partsId(row.symbol) : undefined}
        aria-label={opened ? t("收起分数构成：{0}", row.name ?? row.symbol) : t("分数构成：{0}", row.name ?? row.symbol)}
        onClick={() => setOpen(opened ? null : row.symbol)}>{opened ? t("收起分数构成") : t("分数构成")}</button>
    );
  };
  const news = list.rows.filter(({ isNew }) => isNew).length;
  const narrowed = Boolean(sought || industry || newOnly);
  const count = [
    narrowed ? t("符合的有 {0} 只（名单共 {1} 只）", found.length, list.rows.length)
      : first ? t("{0} 只，这是第一份名单", list.rows.length) : t("{0} 只，其中 {1} 只是新进的", list.rows.length, news),
    shown.length < found.length ? t("显示前 {0} 只", shown.length) : "",
  ].filter(Boolean).join(t("；"));
  /** Puts its code into the search, so that its row is on the screen at once. */
  const seek = (symbol: string): void => { setNeedle(symbol); put({ find: symbol, shown: "" }); };
  /** From the button at the foot of the box, back to the row it was opened from. */
  const close = (symbol: string): void => { setOpen(null); document.getElementById(openId(symbol))?.focus(); };
  return (
    <section className="atlas-surface evening-stocks" data-old={old || undefined} aria-labelledby="evening-stocks-title">
      <header className="atlas-surface-header evening-head"><h2 id="evening-stocks-title">{t("{0} 晚上的名单", list.day)}</h2>{list.lastTraining === LEARNT ? <p className="evening-age">{MODEL_AGE}</p> : null}</header>
      <div className="atlas-surface-body">
        <div className="atlas-form">
          {chooser}
          <Field label={t("查找股票")}>{(control) => <input {...control} type="search" value={needle} placeholder={t("名字或代码")} onChange={(event) => { setNeedle(event.target.value); put({ find: event.target.value, shown: "" }); }} />}</Field>
          <Field label={t("行业")}>{(control) => <select {...control} value={industry} onChange={(event) => put({ industry: event.target.value, shown: "" })}><option value="">{t("全部行业")}</option>{industries.map(([name, count]) => <option key={name} value={name}>{t("{0}（{1}）", name, count)}</option>)}</select>}</Field>
          <Field label={t("排序")}>{(control) => <select {...control} value={order} onChange={(event) => put({ order: event.target.value === "place" ? "" : event.target.value, shown: "" })}>{Object.entries(ORDERS).filter(([id]) => !(first && id === "fresh")).map(([id, { label }]) => <option key={id} value={id}>{label}</option>)}</select>}</Field>
        </div>
        <div className="evening-count">
          <p role="status">
            {t("{0}。", count)}
            {/* they stand last, so nobody finds them otherwise */}
            {held.length && !narrowed ? (
              <>{gap}{t("名单里有 {0} 只是保留的，排在最后：", held.length)}{held.map((row, at) => (
                <Fragment key={row.symbol}>{at ? t("、") : null}<button type="button" className="evening-seek" onClick={() => seek(row.symbol)}>{t("{0}（{1}）", row.name ?? row.symbol, row.symbol)}</button></Fragment>
              ))}{t("。")}</>
            ) : null}
          </p>
          {first ? null : (
            <label className="evening-only-new"><input type="checkbox" checked={newOnly} onChange={(event) => put({ new: event.target.checked ? "1" : "", shown: "" })} />{t("只看新进")}</label>
          )}
        </div>
        {list.marks.length ? <p className="evening-marks"><strong>{t("看这份名单要记住")}{t("：")}</strong>{list.marks.map(said).join(gap)}</p> : null}
        <HowToRead list={list} />
      </div>
      {/* while the rows are scrolled: that this list is not the newest */}
      {old ? <p className="evening-old">{t("{0} 的旧名单", list.day)}</p> : null}
      {shown.length ? (
        <DataTable
          label={t("名单上的股票")} rows={shown} rowKey={({ symbol }) => symbol} height="free"
          below={(row) => (row.kept ? keptWords : open === row.symbol ? <Contributions day={list.day} row={row} close={() => close(row.symbol)} /> : null)}
          card={(row) => (
            <div className="evening-card">
              <p>{link(row)} <code>{row.symbol}</code> {row.isNew && !first ? fresh(row) : null}</p>
              <p>{[...(row.kept ? [t("保留的")] : [t("第 {0} 名", row.place), t("分数 {0}", formatNumber(row.score, 3))]), industryOf(row), t("市值档：{0}", size(row))].join(" · ")}</p>
              {row.ranks ? <p className="evening-places">{LEARNERS.map(({ id, name }) => t("{0} {1}", name, top(row.ranks![id]))).join(" · ")}</p> : null}
              {row.kept ? null : toggle(row)}
            </div>
          )}
          columns={[
            { header: t("股票名称"), short: true, cell: (row) => <span className="evening-name">{link(row)}<code>{row.symbol}</code></span> },
            { header: t("名次"), numeric: true, fact: true, ahead: true, cell: ({ place }) => place ?? <span className="atlas-chip">{t("保留的")}</span> },
            { header: t("分数构成"), short: true, cell: toggle },
            { header: t("分数"), numeric: true, cell: ({ score }) => (score === null ? "—" : formatNumber(score, 3)) },
            { header: t("行业"), short: true, cell: industryOf },
            { header: t("市值档"), short: true, cell: size },
            ...ranked,
            ...(first ? [] : [{ header: t("新进"), short: true, cell: fresh }]),
          ]}
        />
      ) : <p className="atlas-surface-body">{t("没有符合的股票。")}</p>}
      {/* beside every list whose own words hold it, as a note to the table: in no fold */}
      {list.said.some((one) => t(one.zh) === ROUNDING) ? <p className="atlas-note evening-under">{ROUNDING}</p> : null}
      {shown.length < found.length ? (
        <div className="atlas-surface-body"><button type="button" className="atlas-action" onClick={() => { added.current = found[most].symbol; put({ shown: String(most + MORE) }); }}>{t("再显示 {0} 只", Math.min(MORE, found.length - shown.length))}</button></div>
      ) : null}
      {notes}
    </section>
  );
}

/** The third view of the factor lab: the hybrid's list of an evening. No price, return or hit rate stands on it, and nothing leads to an order. */
export function EveningListView(): JSX.Element {
  const [search, setSearch] = useSearchParams();
  const day = search.get("day") ?? undefined;
  const answer = useEveningList(day, true);
  const data = answer.data?.data;
  const latest = (): void => setSearch({ view: "list" });
  const words = data ? eveningLine(data, true) : null;
  /** A list of an earlier day, chosen by hand: nothing on the page speaks of what the command does tonight then. */
  const byHand = Boolean(data?.list && !data.voided && data.list.day !== data.days[0]);
  const entries = data ? [...data.days, ...data.void].sort().reverse() : [];
  // it names the list that is shown; while another is being read, the one that was asked for
  const chosen = (answer.isPlaceholderData ? day : data?.list?.day ?? day) ?? data?.days[0];
  const chooser = data?.days.length && (entries.length > 1 || day && data.broken) ? (
    <Field label={t("看哪一天的名单")}>{(control) => (
      <select {...control} value={chosen} onChange={(event) => setSearch(event.target.value === data.days[0] ? { view: "list" } : { view: "list", day: event.target.value })}>
        {entries.map((one) => <option key={one} value={one} disabled={data.void.includes(one)}>{data.void.includes(one) ? t("{0}（已作废）", one) : one}</option>)}
      </select>
    )}</Field>
  ) : null;
  return (
    <div className="atlas-stack evening-view">
      {words?.notice.length ? (
        <section className="atlas-surface" data-rail="warning" role="status" aria-label={t("先看这里")}>
          <div className="atlas-surface-body">
            <p>{words.notice.map((one, at) => <Fragment key={one}>{at === 0 ? <strong>{one}</strong> : <>{gap}{one}</>}</Fragment>)}</p>
            {day && data?.list?.day !== data?.days[0] || day && data?.voided ? <p><button type="button" className="atlas-action" onClick={latest}>{t("看最新一份")}</button></p> : null}
          </div>
        </section>
      ) : null}
      {data && data.state !== "noResult" && words ? <Lead data={data} words={words} byHand={byHand} /> : null}
      {data?.state === "noResult" ? <p role="status">{words?.now}</p> : <Verdict />}
      {answer.error ? (
        <>
          <StateView state="error" title={day ? t("读不到 {0} 的名单", day) : t("读不到晚间名单")} detail={answer.error.message} />
          {day ? <button type="button" className="atlas-action" onClick={latest}>{t("看最新一份")}</button> : null}
        </>
      ) : !data || !words ? <StateView state="loading" /> : data.list ? (
        <Stocks list={data.list} chooser={chooser} old={shownIsOld(data)} notes={<EveningNotes data={data} also={byHand ? [] : words.also} />} />
      ) : chooser}
    </div>
  );
}
