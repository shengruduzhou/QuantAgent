import { Fragment, type CSSProperties, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { useRegister } from "../../api/register";
import { useDataSources, type Apart, type DataSource, type DataSources, type PartKind, type SourceCheck, type SourceState, type SourceTable } from "../../api/sources";
import { StateView } from "../../components/StateView";
import { useOperationsHealth } from "../../hooks/useOperationsHealth";
import { beijingTime, chinaToday, formatNumber, formatPercent, weekday, withWeekday } from "../../utils/format";
import type { Tone } from "../operations/labels";
import { panelFollows } from "../operations/prices";
import { StateIcon } from "../operations/StateIcon";
import { QUESTION } from "../runs/ResearchQuestions";
import { backTo, useOpened } from "../workbench/bring";
import { DataTable } from "../workbench/DataTable";
import { Command, Days, Fact, Path } from "../workbench/parts";
import { gap, t, tx } from "../../i18n";

const STATE: Record<SourceState, { label: string; tone: Tone }> = {
  passed: { label: t("全部通过"), tone: "success" },
  limited: { label: t("部分通过"), tone: "warning" },
  failed: { label: t("未通过"), tone: "danger" },
  unmeasured: { label: t("没有测量"), tone: "neutral" },
};
/** One check is not "all" of them. */
const stateOf = ({ state }: SourceCheck): string => (state === "passed" ? t("通过") : STATE[state].label);

/** What did not pass comes first. */
const WORST_FIRST: SourceState[] = ["failed", "unmeasured", "limited", "passed"];

const PROBLEM: Record<NonNullable<DataSource["problem"]>, string> = {
  missing: t("有文件不在原来的位置"),
  unreadable: t("有一份清单读不出来"),
  otherVersion: t("检查时用的是另一版文件，对现在这一版什么也没说"),
};

/** The first year of the picture. A source that begins earlier runs in from the left. */
const FROM = 2010;
/** Every second year has its number, on a phone every fourth. */
const STEP = 2;
/** As many days or stretches of days are named one by one. */
const FEW = 3;
/** The one source whose days the table of daily prices gets later. */
const SNAPSHOTS = "closing-snapshots";

const count = (value: number): string => formatNumber(value, 0);
const listed = (names: ReactNode[]): ReactNode => names.map((name, index) => <Fragment key={index}>{index ? t("、") : null}{name}</Fragment>);

/** The trading days that were missed and cannot be made up. */
function Lost({ days }: { days: string[] }): JSX.Element {
  const at = (day: string): JSX.Element => <time>{day}</time>;
  return <>{tx("漏了 {0} 天，补不回来：{1}", days.length, days.length > FEW ? tx("{0} 至 {1}", at(days[0]), at(days[days.length - 1])) : listed(days.map(at)))}</>;
}

function Period({ of: { dateStart, dateEnd } }: { of: Pick<DataSource, "dateStart" | "dateEnd"> }): JSX.Element {
  return dateStart && dateEnd ? <span className="period">{tx("{0} 至 {1}", <time>{dateStart}</time>, <time>{dateEnd}</time>)}</span> : <>{t("未记录")}</>;
}

function size({ rows, stocks }: Pick<DataSource, "rows" | "stocks">): string {
  if (rows === null) return t("未记录");
  return stocks ? t("{0} 只股票，{1} 行", count(stocks), count(rows)) : t("{0} 行", count(rows));
}

/** How many checks there are and what became of each: "13 项里 12 项通过，1 项未通过". A line breaks only between two of these parts. */
function counted({ checks }: DataSource): string {
  const of = (state: SourceState): number => checks.filter((check) => check.state === state).length;
  const [all, passed, limited, failed, unmeasured] = [checks.length, of("passed"), of("limited"), of("failed"), of("unmeasured")];
  if (!all) return t("没有检查过");
  // "0 of 8 passed" beside "partly passed" would look like a contradiction.
  const inPart = !passed && limited > 0;
  return [
    inPart ? t("{0} 项里 {1} 项部分通过", all, limited) : t("{0} 项里 {1} 项通过", all, passed),
    limited && !inPart ? t("{0} 项部分通过", limited) : "",
    failed ? t("{0} 项未通过", failed) : "",
    unmeasured ? t("{0} 项没有做", unmeasured) : "",
  ].filter(Boolean).map((part) => part.replaceAll(" ", "\u00a0")).join(t("，"));
}

/** "2016", "2017–2020"; some parts are several years themselves: "2014-2015". */
function years([first, last]: [string, string]): string {
  const [from, to] = [first.slice(0, 4), last.slice(-4)];
  return from === to ? from : `${from}–${to}`;
}

/** The years or days that a check did not pass, and those in which it could not be made in full. */
function Missed({ of: { state, count: some, of, runs }, by, dates }: { of: Apart; by: PartKind | null; dates?: boolean }): JSX.Element {
  const many = by === "day" ? t("{0} 天里的 {1} 天", of, some) : t("{0} 次里的 {1} 次", of, some);
  const names = by === "year" ? (dates ? t("{0} 年", runs.map(years).join(t("、"))) : runs.map(years).join(t("、")))
    : !dates || runs.length > FEW ? many
      : tx("{0}（{1}）", many, listed(runs.map(([first, last]) => (first === last ? <time>{first}</time> : tx("{0} 至 {1}", <time>{first}</time>, <time>{last}</time>)))));
  return <>{state === "failed" ? tx("没有通过：{0}", names) : tx("没有比全：{0}", names)}</>;
}

/** Why a source has not simply passed. The first one goes into the table, all of them into the tip. */
function reasons({ problem, by, apart, checks }: DataSource, dates = false): ReactNode[] {
  const named = (state: SourceState): string => checks.filter((check) => check.state === state).map(({ label }) => `“${label}”`).join(t("、"));
  const [failed, unmeasured] = [named("failed"), named("unmeasured")];
  return [
    problem ? PROBLEM[problem] : null,
    apart.length ? apart.map((some, index) => <Fragment key={some.state}>{index ? t("；") : null}<Missed of={some} by={by} dates={dates} /></Fragment>) : null,
    failed ? t("没有通过：{0}", failed) : null,
    unmeasured && !problem ? t("没有做：{0}", unmeasured) : null,
    checks.some(({ inPart, state }) => inPart && state === "limited") ? t("有的检查没有比到每一行") : null,
    checks.some(({ unnamed, state }) => unnamed && state !== "unmeasured") ? t("有的检查文件没有写明查的是哪一版") : null,
  ].filter(Boolean);
}

type Pressed = (id: string, from: Element) => void;

function Name({ source, selected, pressed }: { source: DataSource; selected: string; pressed: Pressed }): JSX.Element {
  return <Link to={`/runtime?view=sources&source=${source.id}`} aria-current={source.id === selected || undefined} onClick={(event) => pressed(source.id, event.currentTarget)}>{source.label}</Link>;
}

function Next({ day }: { day: string | null }): JSX.Element {
  if (day !== null && day > chinaToday()) return <span>{t("下一次 {0}", withWeekday(day))}</span>;
  return <em>{day === null ? t("读不到交易日历，算不出下一次") : day === chinaToday() ? t("今天要做") : t("原定 {0}，还没做", day)}</em>;
}

/** What no job does: how often, when it was last done, when it is due, and the commands. */
function ByHand({ sources }: { sources: DataSource[] }): JSX.Element | null {
  const isDue = (next: string | null): boolean => next !== null && next <= chinaToday();
  // First what is due and lost for good if it is not done now, then the others by their day.
  const place = ({ next, canWait }: DataSource["byHand"] & object): string => `${isDue(next) && !canWait ? 0 : 1} ${next ?? ""}`;
  // What was missed since the last time stands here until the next time; from then on it is a fact of the source.
  const work = sources.flatMap(({ id, label, lost, byHand }) => (byHand ? [{ id, label, ...byHand, lost: lost.filter((day) => day > (byHand.through ?? "")) }] : []))
    .sort((left, right) => place(left).localeCompare(place(right)));
  if (!work.length) return null;
  return (
    <section id="by-hand" className="atlas-surface" aria-labelledby="by-hand-title">
      <header className="atlas-surface-header"><h2 id="by-hand-title">{t("要你做的")}</h2><small>{t("没有定时任务替你做这些。日期是北京时间")}</small></header>
      <div className="source-work">
        {work.map(({ id, label, often, note, done, through, next, until, steps, lost }, index) => (
          <details key={id} open={!index || isDue(next)}>
            <summary>
              <strong>{label}</strong>
              <Next day={next} />
              <span>{done ? t("上一次 {0}", done) : t("还没有做过")}</span>
              <span>{often}{until ? <> <small>{t("最迟 {0}开盘前", withWeekday(until))}</small></> : null}</span>
              {lost.length ? <span className="ops-state" data-tone="danger"><StateIcon tone="danger" /><span><Lost days={lost} /></span></span> : null}
            </summary>
            <p><Days>{note}</Days>{gap}{through ? <Days>{t("现在的数据到 {0}。", through)}</Days> : null}</p>
            {steps.length > 1 ? <ol>{steps.map(({ does, command }) => <li key={command}>{does}<Command>{command}</Command></li>)}</ol> : steps.map(({ does, command }) => <div key={command}>{does}<Command>{command}</Command></div>)}
          </details>
        ))}
      </div>
    </section>
  );
}

/** One row per source and one axis for all of them: which source covers which years, and what its checks found. */
function Years({ sources, returnsUntil, blindFrom, selected, pressed }: DataSources & { sources: DataSource[]; selected: string; pressed: Pressed }): JSX.Element {
  const until = Number([chinaToday(), ...sources.map(({ dateEnd }) => dateEnd ?? "")].sort().at(-1)?.slice(0, 4)) + 1;
  const [first, last] = [Date.UTC(FROM), Date.UTC(until)];
  const at = (day: string): string => `${(Math.min(Math.max((Date.parse(day) - first) / (last - first), 0), 1) * 100).toFixed(3)}%`;
  const subjects = [...new Set(sources.map(({ subject }) => subject))];
  const states = (Object.keys(STATE) as SourceState[]).map((state) => ({ state, sources: sources.filter(({ result }) => result === state).length })).filter(({ sources: some }) => some);
  /** The part of a bar that a run of years or days takes. */
  const mark = ({ dateStart, dateEnd }: DataSource, [from, to]: [string, string]): CSSProperties => ({
    "--from": at([from.length === 10 ? from : `${from.slice(0, 4)}-01-01`, dateStart ?? ""].sort()[1]),
    "--to": at([to.length === 10 ? to : `${to.slice(-4)}-12-31`, dateEnd ?? ""].sort()[0]),
  }) as CSSProperties;
  return (
    <section className="atlas-surface" id="years" aria-labelledby="years-title">
      <header className="atlas-surface-header">
        <h2 id="years-title">{t("每个来源覆盖的年份")}</h2>
        <div className="atlas-row">{states.map(({ state, sources: some }) => <span className="ops-state" data-tone={STATE[state].tone} key={state}><StateIcon tone={STATE[state].tone} />{t("{0} {1} 个", STATE[state].label, some)}</span>)}</div>
      </header>
      <p className="atlas-note years-note">{t("绿色只说明我们做过的检查都通过了；来源本身的限制仍然在，点开一行就能看到。")}</p>
      <div className="years" style={{ "--step": `${(STEP / (until - FROM)) * 100}%`, "--blind": at(blindFrom), ...(returnsUntil ? { "--returns": at(returnsUntil) } : {}) } as CSSProperties}>
        <div className="years-head">
          <div>
            <p data-mark="blind">{t("盲测从 {0} 开始", blindFrom)}</p>
            <p data-mark={returnsUntil ? "returns" : undefined}>{returnsUntil ? t("研究只用到 {0} 的收益", returnsUntil) : t("读不到研究只用到哪天的收益")}</p>
            {Array.from({ length: Math.ceil((until - FROM) / STEP) }, (_, index) => <b key={index} style={{ left: `${(index * STEP * 100) / (until - FROM)}%` }} aria-hidden="true">{FROM + index * STEP}</b>)}
          </div>
        </div>
        {subjects.map((subject) => (
          <div className="years-subject" key={subject}>
            <h3>{subject}</h3>
            <ul>
              {sources.filter((source) => source.subject === subject).map((source) => {
                const { id, dateStart, dateEnd, result, by, apart } = source;
                const { label, tone } = STATE[result];
                return (
                  <li key={id} data-selected={id === selected || undefined}>
                    <Name source={source} selected={selected} pressed={pressed} />
                    <span className="ops-state" data-tone={tone}><StateIcon tone={tone} />{label}<small>{counted(source)}</small></span>
                    <div className="years-track" style={dateStart && dateEnd ? { "--from": at(dateStart), "--to": at(dateEnd) } as CSSProperties : undefined}>
                      {dateStart && dateEnd ? <i data-tone={tone} data-earlier={Date.parse(dateStart) < first || undefined} /> : <em>{t("起止日期没有记录")}</em>}
                      {/* What failed is drawn last: a year can have failed in one check and be missing in another. */}
                      {by === "time" ? null : [...apart].reverse().flatMap(({ state, runs }) => runs.map((run) => <i key={`${state} ${run[0]}`} data-missed={state} style={mark(source, run)} />))}
                      <small><strong><Period of={source} /></strong><span>{size(source)}</span><span>{counted(source)}</span>{reasons(source, true).map((words, index) => <span key={index}>{words}</span>)}</small>
                    </div>
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </div>
      <p className="atlas-note years-note">
        {t("灰色部分留给盲测，研究不能用那里的收益。")}{gap}{returnsUntil ? t("两条线之间已经隔离，只能检查数据质量。") : null}
        {" "}<span><i data-missed="failed" />{t("那几年没有通过")}</span> <span><i data-missed="unmeasured" />{t("那几年没有比全")}</span>
      </p>
    </section>
  );
}

/** What one check found, in one line: its state, where it did not pass or was not made, its figure, and what limits it. */
function Found({ check }: { check: SourceCheck }): JSX.Element {
  const parts: ReactNode[] = [
    stateOf(check),
    ...check.apart.map((some) => <Missed key={some.state} of={some} by={check.by} dates />),
    check.figure,
    check.unmade,
    // What is not the whole never reads 100 %.
    !check.inPart || check.state === "unmeasured" ? null : check.reached === null ? t("没有比到每一行") : t("只比了 {0} 的行", formatPercent(Math.min(check.reached, 0.999), 1)),
    check.unnamed && check.state !== "unmeasured" ? t("检查文件没有写明查的是哪一版") : null,
  ].filter(Boolean);
  return <small>{parts.map((words, index) => <Fragment key={index}>{index ? " · " : null}{words}</Fragment>)}{check.minor ? <span><Days>{t("为什么整个来源不算没通过：{0}", check.minor)}</Days></span> : null}</small>;
}

function Checks({ source: { checks, problem, checksPaths } }: { source: DataSource }): JSX.Element {
  return (
    <>
      <h3>{t("检查结果")}</h3>
      {problem ? <p>{t("{0}，所以算作没有测量。", PROBLEM[problem])}</p> : null}
      {checks.length ? (
        <ul className="source-checks" aria-label={t("检查结果")}>
          {[...checks].sort((left, right) => WORST_FIRST.indexOf(left.state) - WORST_FIRST.indexOf(right.state)).map((check) => (
            <li key={check.label}>
              <span className="ops-state" data-tone={STATE[check.state].tone}><StateIcon tone={STATE[check.state].tone} /></span>
              <div>{check.label}<Found check={check} /></div>
            </li>
          ))}
        </ul>
      ) : <p>{t("没有检查过。")}</p>}
      {checksPaths.length ? <p className="atlas-note">{t("结果读自")} {listed(checksPaths.map((path) => <Path>{path}</Path>))}</p> : null}
    </>
  );
}

function Table({ table }: { table: SourceTable }): JSX.Element {
  return (
    <dl className="atlas-facts">
      <Fact label={t("路径")}><Path>{table.tablePath}</Path>{table.found ? null : <span className="ops-state" data-tone="danger">{t("没有找到")}</span>}</Fact>
      <Fact label={t("生成时间")}>{beijingTime(table.builtAt) ?? t("未记录")}</Fact>
      <Fact label={t("数字读自")}><Path>{table.manifestPath}</Path>{table.readable ? null : <span className="ops-state" data-tone="danger">{t("读不出来")}</span>}</Fact>
      {table.contentHash && !table.sha256 ? <Fact label={t("内容指纹")}><code>{table.contentHash}</code><small>{t("它由表里的内容算出，不是文件的 SHA-256，不能用 sha256sum 核对。")}</small></Fact> : (
        <Fact label={t("SHA-256")}>{table.sha256 && table.sha256Command ? <><Command>{table.sha256Command}</Command><small>{t("输出必须以这一串开头：")}</small><code>{table.sha256}</code></> : t("未记录")}</Fact>
      )}
    </dl>
  );
}

function SourceDetail({ source }: { source: DataSource }): JSX.Element {
  const questions = useRegister().data?.data.questions;
  const prices = useOperationsHealth().health?.prices;
  const follows = prices && panelFollows(prices);
  const { tables, usedBy, version } = source;
  const { label, tone } = STATE[source.result];
  return (
    <aside id="source" className="atlas-surface" aria-label={t("选中的来源")}>
      <header className="atlas-surface-header"><h2>{source.label}{version ? <> <span className="version">{version}</span></> : null}</h2><span className="atlas-chip" data-tone={tone}>{label}</span></header>
      <div className="atlas-surface-body">
        <p className="atlas-row"><strong>{counted(source)}</strong><button type="button" className="atlas-action" onClick={(event) => backTo(event.currentTarget, "#years a[aria-current]")}>{t("回到上面的图")}</button></p>
        <p>{source.holds}</p>
        <dl className="atlas-facts">
          <Fact label={t("一行是")}>{source.row}</Fact>
          <Fact label={t("日期")}><Period of={source} />{source.lost.length ? <small><Lost days={source.lost} /></small> : null}</Fact>
          <Fact label={t("规模")}>{size(source)}</Fact>
          <Fact label={t("来源")}>{source.supplier}<small>{source.terms ?? t("使用条件没有记录：不要转给别人")}</small></Fact>
          <Fact label={t("更新")}>{source.renewal}{source.byHand ? <small>{t("日子和命令在上面的“要你做的”里")}</small> : null}{source.id === SNAPSHOTS && prices?.panel && follows ? <small><Days>{t("比日线主表新：主表到 {0}，{1}", prices.panel, follows)}</Days></small> : null}</Fact>
        </dl>
        <Checks source={source} />
        <h3>{t("限制")}</h3>
        <ul className="reason-list">{source.limits.map((limit) => <li key={limit}><Days>{limit}</Days></li>)}</ul>
        <h3>{t("用到它的研究问题")}</h3>
        {usedBy.length ? (
          <ul className="source-questions">
            {usedBy.map((id) => {
              const question = questions?.find((row) => row.id === id);
              return <li key={id}><Link className="ops-link" to={`/runs#${id}`}>{question?.question ?? id}</Link>{question ? <span className="atlas-chip" data-tone={QUESTION[question.status].tone}>{QUESTION[question.status].label}</span> : null}</li>;
            })}
          </ul>
        ) : <p>{t("登记过的研究问题都还没有用到它。")}</p>}
        <h3>{t("文件")}</h3>
        {tables.length === 1 ? <Table table={tables[0]} /> : (
          <div className="source-tables">
            {tables.map((table) => (
              <details key={table.tablePath}>
                <summary>{table.label}<small>{table.rows === null ? t("未记录") : t("{0} 行", count(table.rows))}</small>{table.dateStart ? <small><Period of={table} /></small> : null}</summary>
                <Table table={table} />
              </details>
            ))}
          </div>
        )}
      </div>
    </aside>
  );
}

/** What stands under the name of the newest closing prices: when the table of daily prices gets them too. */
function useNote(): (source: DataSource) => string | null {
  const due = useOperationsHealth().health?.prices.panelDueOn;
  return ({ id }) => (id !== SNAPSHOTS || !due ? null : due < chinaToday() ? t("比日线主表新；主表还没更新") : t("比日线主表新；主表{0}更新", weekday(due)));
}

/** Which research data there are, where they come from, for which years, and whether they passed their checks. */
export function SourcesView({ requested }: { requested: string | null }): JSX.Element {
  const answer = useDataSources();
  const data = answer.data?.data;
  const sources = data?.sources;
  const chosen = sources?.find(({ id }) => id === requested) ?? sources?.[0];
  const pressed = useOpened("source", chosen?.id);
  const note = useNote();
  if (!data) return answer.isPending ? <StateView state="loading" detail={t("正在读取各张表的清单和检查结果。")} /> : <StateView state="error" title={t("读不到研究数据的来源")} detail={answer.error?.message} />;
  if (!sources || !chosen) return <StateView state="error" title={t("读不到研究数据的来源")} detail={data.sourcePath} />;
  return (
    <div className="atlas-stack">
      <ByHand sources={sources} />
      <Years {...data} sources={sources} selected={chosen.id} pressed={pressed} />
      <div className="atlas-split">
        <section className="atlas-surface source-list" aria-labelledby="sources-title">
          <header className="atlas-surface-header"><h2 id="sources-title">{t("研究用的数据")}</h2><small>{t("数字和结果都读自各张表的清单和检查文件")}</small></header>
          <DataTable
            label={t("研究用的数据")} rows={sources} rowKey={({ id }) => id} selected={chosen.id} height="page" note={note}
            columns={[
              { header: t("来源"), cell: (source) => <><Name source={source} selected={chosen.id} pressed={pressed} />{source.version ? <> <span className="version">{source.version}</span></> : null}</> },
              { header: t("日期和规模"), cell: (source) => <><Period of={source} /><small>{size(source)}</small></> },
              { header: t("检查结果"), cell: (source) => <><span className="atlas-chip" data-tone={STATE[source.result].tone}>{STATE[source.result].label}</span> {counted(source)}<small>{reasons(source)[0]}</small></> },
            ]}
          />
        </section>
        <SourceDetail key={chosen.id} source={chosen} />
      </div>
    </div>
  );
}
