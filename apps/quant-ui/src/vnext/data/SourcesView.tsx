import { Fragment, type CSSProperties } from "react";
import { Link } from "react-router-dom";
import { useRegister } from "../../api/register";
import { useDataSources, type DataSource, type DataSources, type SourceCheck, type SourceState, type SourceTable } from "../../api/sources";
import { StateView } from "../../components/StateView";
import { beijingTime, chinaToday, formatNumber } from "../../utils/format";
import type { Tone } from "../operations/labels";
import { StateIcon } from "../operations/StateIcon";
import { QUESTION } from "../runs/ResearchQuestions";
import { useOpened } from "../workbench/bring";
import { DataTable } from "../workbench/DataTable";
import { Command, Fact, Path } from "../workbench/parts";
import { t, tx } from "../../i18n";

const STATE: Record<SourceState, { label: string; tone: Tone }> = {
  passed: { label: t("通过"), tone: "success" },
  limited: { label: t("部分通过"), tone: "warning" },
  failed: { label: t("未通过"), tone: "danger" },
  missing: { label: t("没有找到"), tone: "danger" },
  unknown: { label: t("未知"), tone: "warning" },
  unchecked: { label: t("没有检查"), tone: "neutral" },
};

/** What did not pass comes first. */
const WORST_FIRST: SourceState[] = ["failed", "missing", "unknown", "limited", "unchecked", "passed"];

/** The first year of the picture. A source that begins earlier runs in from the left. */
const FROM = 2010;
/** Every second year has its number, on a phone every fourth. */
const STEP = 2;

const count = (value: number): string => formatNumber(value, 0);
const inYears = (names: string[]): boolean => names.every((name) => /^\d{4}$/.test(name));
const counted = ({ tables }: DataSource): number => tables.filter((table) => table.counted).length;

function Period({ of: { dateStart, dateEnd } }: { of: Pick<DataSource, "dateStart" | "dateEnd"> }): JSX.Element {
  return dateStart && dateEnd ? <span className="period">{tx("{0} 至 {1}", <time>{dateStart}</time>, <time>{dateEnd}</time>)}</span> : <>{t("未记录")}</>;
}

function size({ rows, stocks }: Pick<DataSource, "rows" | "stocks">): string {
  if (rows === null) return t("未记录");
  return stocks ? t("{0} 只股票，{1} 行", count(stocks), count(rows)) : t("{0} 行", count(rows));
}

/** One line under the result: the years that some check did not pass, or how many checks passed. */
function summary({ checks }: DataSource): string {
  const failed = [...new Set(checks.flatMap(({ except }) => except.flatMap(({ state, of }) => (state === "failed" ? of : []))))].sort();
  if (failed.length && inYears(failed)) return t("除 {0} 年外", failed.join(t("、")));
  const passed = checks.filter(({ state }) => state === "passed").length;
  if (passed < checks.length) return t("{0} 项里 {1} 项通过", checks.length, passed);
  return passed ? t("{0} 项检查", passed) : "";
}

/** The years or days that a check sets apart from the rest. */
function Apart({ state, of }: SourceCheck["except"][number]): JSX.Element {
  const names = inYears(of) ? t("{0} 年", of.join(t("、"))) : of.map((day, index) => <Fragment key={day}>{index ? t("、") : null}<time>{day}</time></Fragment>);
  return <>{state === "failed" ? tx("没有通过：{0}", names) : state === "unchecked" ? tx("没有检查：{0}", names) : tx("没有记录：{0}", names)}</>;
}

type Pressed = (id: string, from: Element) => void;

function Name({ source, selected, pressed }: { source: DataSource; selected: string; pressed: Pressed }): JSX.Element {
  return <Link to={`/runtime?view=sources&source=${source.id}`} aria-current={source.id === selected || undefined} onClick={(event) => pressed(source.id, event.currentTarget)}>{source.label}</Link>;
}

/** One row per source and one axis for all of them: which source covers which years, and what its checks found. */
function Years({ sources, returnsUntil, blindFrom, selected, pressed }: DataSources & { sources: DataSource[]; selected: string; pressed: Pressed }): JSX.Element {
  const until = Number([chinaToday(), ...sources.map(({ dateEnd }) => dateEnd ?? "")].sort().at(-1)?.slice(0, 4)) + 1;
  const [first, last] = [Date.UTC(FROM), Date.UTC(until)];
  const at = (day: string): string => `${(Math.min(Math.max((Date.parse(day) - first) / (last - first), 0), 1) * 100).toFixed(3)}%`;
  const subjects = [...new Set(sources.map(({ subject }) => subject))];
  const states = (Object.keys(STATE) as SourceState[]).map((state) => ({ state, sources: sources.filter(({ result }) => result === state).length })).filter(({ sources: some }) => some);
  return (
    <section className="atlas-surface" aria-labelledby="years-title">
      <header className="atlas-surface-header">
        <h2 id="years-title">{t("每个来源覆盖的年份")}</h2>
        <div className="atlas-row">{states.map(({ state, sources: some }) => <span className="ops-state" data-tone={STATE[state].tone} key={state}><StateIcon tone={STATE[state].tone} />{t("{0} {1} 个", STATE[state].label, some)}</span>)}</div>
      </header>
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
                const { id, dateStart, dateEnd, result } = source;
                const { label, tone } = STATE[result];
                return (
                  <li key={id} data-selected={id === selected || undefined}>
                    <Name source={source} selected={selected} pressed={pressed} />
                    <span className="ops-state" data-tone={tone}><StateIcon tone={tone} />{label}</span>
                    {dateStart && dateEnd ? (
                      <div className="years-track" style={{ "--from": at(dateStart), "--to": at(dateEnd) } as CSSProperties}>
                        <i data-tone={tone} data-earlier={Date.parse(dateStart) < first || undefined} />
                        <small><strong><Period of={source} /></strong>{size(source)}</small>
                      </div>
                    ) : <div className="years-track"><em>{t("起止日期没有记录")}</em></div>}
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </div>
    </section>
  );
}

function Checks({ source: { checks, otherVersion, checksPaths } }: { source: DataSource }): JSX.Element {
  return (
    <>
      <h3>{t("检查结果")}</h3>
      {otherVersion ? <p>{t("检查时用的是另一版文件，对现在这一版什么也没说，所以算作未知。")}</p> : null}
      {checks.length ? (
        <ul className="source-checks" aria-label={t("检查结果")}>
          {[...checks].sort((left, right) => WORST_FIRST.indexOf(left.state) - WORST_FIRST.indexOf(right.state)).map((check) => (
            <li key={check.label}>
              <span className="ops-state" data-tone={STATE[check.state].tone}><StateIcon tone={STATE[check.state].tone} /></span>
              <div>{check.label}<small>{STATE[check.state].label}{check.except.map((some) => <Fragment key={some.state}> · <Apart {...some} /></Fragment>)}{check.figure ? <> · {check.figure}</> : null}</small></div>
            </li>
          ))}
        </ul>
      ) : <p>{t("没有检查过。")}</p>}
      {checksPaths.length ? <p className="atlas-note">{t("结果读自")} {checksPaths.map((path, index) => <Fragment key={path}>{index ? t("、") : null}<Path>{path}</Path></Fragment>)}</p> : null}
    </>
  );
}

function Table({ table }: { table: SourceTable }): JSX.Element {
  return (
    <dl className="atlas-facts">
      <Fact label={t("文件")}><Path>{table.tablePath}</Path>{table.found ? null : <span className="ops-state" data-tone="danger">{STATE.missing.label}</span>}</Fact>
      <Fact label={t("生成时间")}>{beijingTime(table.builtAt) ?? t("未记录")}</Fact>
      <Fact label={t("指纹")}>{table.fingerprint ? <code>{table.fingerprint}</code> : t("未记录")}</Fact>
      <Fact label={t("数字读自")}><Path>{table.manifestPath}</Path></Fact>
    </dl>
  );
}

function SourceDetail({ source }: { source: DataSource }): JSX.Element {
  const questions = useRegister().data?.data.questions;
  const { tables, days, usedBy } = source;
  const { label, tone } = STATE[source.result];
  return (
    <aside id="source" className="atlas-surface" aria-label={t("选中的来源")}>
      <header className="atlas-surface-header"><h2>{source.label}</h2><span className="atlas-chip" data-tone={tone}>{label}</span></header>
      <div className="atlas-surface-body">
        <p>{source.holds}</p>
        <dl className="atlas-facts">
          <Fact label={t("一行是")}>{source.row}</Fact>
          <Fact label={t("日期")}><Period of={source} />{days ? <small>{t("{0} 个交易日", days)}</small> : null}</Fact>
          <Fact label={t("规模")}>{size(source)}{counted(source) > 1 ? <small>{t("{0} 张表合计", counted(source))}</small> : null}</Fact>
          <Fact label={t("来源")}>{source.supplier}<small>{source.terms ?? t("使用条件没有记录")}</small></Fact>
          <Fact label={t("更新")}>{source.renewal}</Fact>
        </dl>
        {source.commands.length ? <><h3>{t("要运行的命令")}</h3>{source.commands.map((command) => <Command key={command}>{command}</Command>)}</> : null}
        <Checks source={source} />
        <h3>{t("限制")}</h3>
        <ul className="reason-list">{source.limits.map((limit) => <li key={limit}>{limit}</li>)}</ul>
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

/** Which research data there are, where they come from, for which years, and whether they passed their checks. */
export function SourcesView({ requested }: { requested: string | null }): JSX.Element {
  const answer = useDataSources();
  const data = answer.data?.data;
  const sources = data?.sources;
  const chosen = sources?.find(({ id }) => id === requested) ?? sources?.[0];
  const pressed = useOpened("source", chosen?.id);
  if (!data) return answer.isPending ? <StateView state="loading" detail={t("正在读取各张表的清单和检查结果。")} /> : <StateView state="error" title={t("读不到研究数据的来源")} detail={answer.error?.message} />;
  if (!sources || !chosen) return <StateView state="error" title={t("读不到研究数据的来源")} detail={data.sourcePath} />;
  return (
    <div className="atlas-stack">
      <Years {...data} sources={sources} selected={chosen.id} pressed={pressed} />
      <div className="atlas-split">
        <section className="atlas-surface source-list" aria-labelledby="sources-title">
          <header className="atlas-surface-header"><h2 id="sources-title">{t("研究用的数据")}</h2><small>{t("数字和结果都读自各张表的清单和检查文件")}</small></header>
          <DataTable
            label={t("研究用的数据")} rows={sources} rowKey={({ id }) => id} selected={chosen.id} height="page"
            note={({ subject, row, renewal }) => [subject, t("一行是：{0}", row), t("更新：{0}", renewal)].map((words) => <span key={words}>{words}</span>)}
            columns={[
              { header: t("来源"), cell: (source) => <Name source={source} selected={chosen.id} pressed={pressed} /> },
              { header: t("日期"), cell: (source) => <Period of={source} /> },
              { header: t("行数"), numeric: true, minor: true, cell: (source) => <>{source.rows === null ? t("未记录") : count(source.rows)}{counted(source) > 1 ? <small>{t("{0} 张表", counted(source))}</small> : null}</> },
              { header: t("股票"), numeric: true, minor: true, cell: ({ stocks }) => (stocks === null ? t("未记录") : stocks ? count(stocks) : t("不按股票")) },
              { header: t("检查结果"), short: true, cell: (source) => <><span className="atlas-chip" data-tone={STATE[source.result].tone}>{STATE[source.result].label}</span><small className="short">{summary(source)}</small></> },
            ]}
          />
        </section>
        <SourceDetail key={chosen.id} source={chosen} />
      </div>
    </div>
  );
}
