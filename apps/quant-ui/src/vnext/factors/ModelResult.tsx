import { ArrowRight } from "@phosphor-icons/react";
import { Link } from "react-router-dom";
import { useRegister, type ResearchQuestion } from "../../api/register";
import type { Interval, ModelResult as Result } from "../../api/types";
import { StateView } from "../../components/StateView";
import { formatNumber, formatPercent } from "../../utils/format";
import { GoalInterval, points } from "../dashboard/GoalInterval";
import { trustLabel } from "../research/labels";
import { sentences, StandingChip } from "../research/standing";
import { NOTHING_TO_DO, QUESTION } from "../runs/ResearchQuestions";
import { DataTable } from "../workbench/DataTable";
import { Command, Path } from "../workbench/parts";
import { BEFORE_A_RESULT, MODEL, useModelResult } from "./modelState";
import { t, tx } from "../../i18n";

type Published = Extract<Result, { state: "published" }>;

/** What each of the five models leaves out, in the order of the registration. */
const WITHOUT: Record<string, string> = {
  no_company: t("公司财报"), no_published: t("公开研究里的价量与风险指标"), no_flows: t("日内成交与资金、持有人、公告"),
  no_own: t("自己的因子"), no_nets: t("两种神经网络（前馈网络和 GRU）"),
};
const STYLES: Record<string, string> = {
  "small size": t("小市值"), "low volatility": t("低波动"), "low turnover": t("低换手"), reversal: t("反转（买近 20 日涨得少的）"), value: t("低估值（账面市值比高）"),
};
const SIZES: Record<string, string> = {
  small: t("在小市值的三分之一里挑股票"), middle: t("在中市值的三分之一里挑股票"), large: t("在大市值的三分之一里挑股票"), weights: t("三档各放多少钱"), rest: t("成本和其他"),
};
/** What comes next, by the state in the register. */
const NEXT: Partial<Record<ResearchQuestion["status"], string>> = {
  preparing: t("下一步：把问题和判定标准登记下来，然后运行唯一一次检验。"),
  registered: t("问题和判定标准已经登记，下一步是运行唯一一次检验。"),
  running: t("检验正在运行，结论出来后写在这里。"),
};

const WORSE: Record<string, string> = { EFFECTIVE: t("有效"), "CANNOT TELL": t("无法判定"), "CLOSED (this configuration)": t("关闭（仅本配置）") };

const signed = (value: number): string => points(Math.round(value * 100) / 100);
const between = ({ low, high }: Pick<Interval, "low" | "high">): string => t("{0} 到 {1}", signed(low), signed(high));
const holdsZero = ({ low, high }: Interval): boolean => low <= 0 && high >= 0;

/** Dots and intervals on one scale with zero; the figures stand beside them. All of one colour: a part is neither good nor bad. */
function Intervals({ label, rows, names }: { label: string; rows: Interval[]; names: Record<string, string> }): JSX.Element {
  const low = Math.min(0, ...rows.map((row) => row.low));
  const high = Math.max(0, ...rows.map((row) => row.high));
  const pad = (high - low || 1) * 0.06;
  const at = (value: number): number => ((value - low + pad) / (high - low + 2 * pad)) * 100;
  return (
    <DataTable
      label={label} rows={rows} rowKey={({ id }) => id}
      columns={[
        { header: t("部分"), cell: ({ id }) => names[id] ?? id },
        {
          header: t("图（竖线是零）"), cell: (row) => (
            <span className="model-interval" aria-hidden="true">
              <i data-zero="true" style={{ left: `${at(0)}%` }} /><i data-range="true" style={{ left: `${at(row.low)}%`, right: `${100 - at(row.high)}%` }} /><i data-point="true" style={{ left: `${at(row.point)}%` }} />
            </span>
          ),
        },
        { header: t("百分点 / 年"), numeric: true, cell: ({ point }) => signed(point) },
        { header: t("95% 区间"), numeric: true, cell: (row) => <>{between(row)}{holdsZero(row) ? <small>{t("区间含零：看不出有没有")}</small> : null}</> },
      ]}
    />
  );
}

const measuredSaid = (passed: boolean | null, measured: string | null): string =>
  t("{0}（{1}）", passed === null ? t("无法判定") : passed ? t("达到") : t("没有达到"), measured ?? t("没有记录"));

/** All fourteen, the missed ones first; folded only where every one holds. */
function Conditions({ conditions }: { conditions: Published["conditions"] }): JSX.Element {
  const ordered = [...conditions].sort((a, b) => Number(a.passed === true) - Number(b.passed === true));
  return (
    <details open={conditions.some(({ passed }) => passed !== true)}>
      <summary>{t("另外 {0} 项条件逐项", conditions.length)}</summary>
      <ul className="reason-list">{ordered.map(({ id, label, passed, measured }) => <li key={id}>{label}{t("：")}{passed === true ? measuredSaid(passed, measured) : <strong>{measuredSaid(passed, measured)}</strong>}</li>)}</ul>
    </details>
  );
}

const share = (value: number | null): string => (value === null ? t("没有记录") : formatPercent(value));

/** The owner's question first: reached or not, and the figures it turns on, all from the published record. */
function Headline({ result, goal }: { result: Published; goal: number | null }): JSX.Element {
  const held = result.conditions.filter(({ passed }) => passed === true).length;
  const grown = result.goal?.passed ?? null;
  const all = held === result.conditions.length && result.excess.low > 0;
  const { model, comparison, worstYear, excess } = result;
  return (
    <>
      <p className="model-verdict">
        <strong>{grown === null ? t("目标：记录里判不出来。") : !grown ? t("目标：没有达到。") : all ? t("目标：达到。") : t("目标：没有达到。年增长之差够了，但其他条件没有全部达到。")}</strong>
        {" "}{t("另外 {0} 项条件达到 {1} 项。", result.conditions.length, held)}
      </p>
      <dl className="model-headline">
        <dt>{t("每年增长")}</dt>
        <dd>
          {t("模型 {0}，可交易股票的等权组合 {1}。", share(model.growth), share(comparison.growth))}{" "}
          <strong>{result.growthGap === null ? t("两者相差多少：没有记录。") : t("相差 {0} 个百分点。", signed(result.growthGap))}</strong>{" "}
          {goal === null ? t("目标要求相差多少，研究登记里读不到。") : t("目标要求 {0} 个百分点。", points(goal))}
        </dd>
        <dt>{t("扣除成本后每年净超额（登记的算法）")}</dt>
        <dd>{t("每年 {0} 个百分点，95% 区间 {1}。", signed(excess.point), between(excess))}</dd>
        <dt>{t("整段时间里从高点到低点的最大跌幅")}</dt>
        <dd>{t("模型 {0}，等权组合 {1}。", share(model.fall), share(comparison.fall))}</dd>
        <dt>{t("单个自然年之内最差的跌幅")}</dt>
        <dd>{worstYear ? <>{measuredSaid(worstYear.passed, worstYear.measured)}{t("：")}{worstYear.label}</> : t("没有记录")}</dd>
        <dt>{t("检验区间")}</dt>
        <dd>{result.start && result.end ? t("{0} 至 {1}", result.start, result.end) : t("没有记录")}</dd>
      </dl>
    </>
  );
}

/** What the registration has said with every verdict, each from the record: nothing is typed that a record could contradict. */
function Caveats({ result }: { result: Published }): JSX.Element {
  const words: Record<string, string> = { goal: t("达到目标"), effective: t("有效"), unknown: t("无法判定"), closed: t("关闭（仅本配置）"), none: t("没有结论") };
  const earlier = Object.entries(result.earlier ?? {}).map(([word, times]) => t("{0} {1} 次", words[word] ?? word, times));
  return (
    <ul className="reason-list">
      {result.trustClass === "searched_validation" ? <li>{t("这不是独立的证实：检验用的这些年份，以前的研究已经用过。")}</li> : null}
      <li>{result.earlier === null ? t("此前几次检验的结论：记录里没有这一项。") : t("此前 {0} 次检验的结论：{1}。", Object.values(result.earlier).reduce((sum, times) => sum + times, 0), earlier.join(t("；")))}</li>
      <li>{result.limitsKept === true ? t("登记里写的机器限制（内存、显卡、时间）：守住了。") : result.limitsKept === false ? t("登记里写的机器限制（内存、显卡、时间）：没有守住。")
        : result.limitsKept === null ? t("登记里写的机器限制（内存、显卡、时间）：有没有守住，不知道。") : t("登记里写的机器限制（内存、显卡、时间）：记录里没有这一项。")}</li>
      {result.lessNewestRound ? <li>{t("比之前最新一轮的模型每年多 {0} 个百分点（95% 区间 {1}）。这个数不决定任何事。", signed(result.lessNewestRound.point), between(result.lessNewestRound))}</li> : null}
    </ul>
  );
}

function WhereFrom({ found }: { found: Published["whereFrom"] }): JSX.Element {
  if (!found) return <p>{t("收益从哪里来（风格和市值）还没有算出来。")}</p>;
  if (found.state === "unreadable") return <p>{tx("收益来源的文件读不了或被改过，不显示数字：{0}", <Path>{found.sourcePath}</Path>)}</p>;
  const explained = found.styles.reduce((sum, { explains }) => sum + explains, 0);
  const rows = [...found.styles, { id: "rest", explains: found.left.point }, { id: "total", explains: explained + found.left.point }];
  const names: Record<string, string> = { ...STYLES, rest: t("五种风格解释不了的部分"), total: t("合计") };
  return (
    <>
      <p><strong>{found.main === null ? t("按记录，看不出哪一部分是主要来源。") : found.main === "rest" ? t("多出来的收益，大部分是五种常见风格解释不了的。") : t("多出来的收益，大部分来自这一种风格：{0}。", STYLES[found.main] ?? found.main)}</strong>{" "}{t("这一节只是描述，不决定任何结论，也不能当作证明。")}</p>
      <DataTable
        label={t("多出来的收益按风格拆开")} rows={rows} rowKey={({ id }) => id} cards={false}
        columns={[{ header: t("风格"), cell: ({ id }) => names[id] ?? id }, { header: t("百分点 / 年"), numeric: true, cell: ({ explains }) => signed(explains) }]}
      />
      <p>{t("解释不了的部分的 95% 区间是 {0}；五种风格各自的数字没有区间。五种风格能解释每天涨跌起伏的 {1}（说的是起伏，不是收益）。", between(found.left), formatPercent(found.explained, 0))}</p>
      <p><strong>{t("按市值大小分开看")}</strong></p>
      <p>{t("下面五行加起来就是每年多出来的部分。")}</p>
      <Intervals label={t("按市值大小分开看")} rows={found.size} names={SIZES} />
      <p>{t("组合的钱平均下来是：小市值 {0}，中市值 {1}，大市值 {2}。", formatPercent(found.shares.small, 0), formatPercent(found.shares.middle, 0), formatPercent(found.shares.large, 0))}</p>
    </>
  );
}

/** Published with the verdict, as the registration demands; where it would make the verdict worse, the verdict is not to be quoted alone. */
function PriceSteps({ found }: { found: Published["priceSteps"] }): JSX.Element {
  if (!found) return <p>{t("还有一项检查没做完：两个数据来源对部分股价调整不一致，它对结论的影响还没算。")}</p>;
  if (found.state === "unreadable") return <p><strong>{t("股价调整更正的记录读不了或被改过，上面的结论不能单独引用。")}</strong></p>;
  if (found.correction === null) return <p><strong>{t("股价调整的更正现在不能引用：有一个组合在公式不适用的那天持有股票，要先查明原因。")}</strong></p>;
  return found.worse ? (
    <p><strong>{t("两个数据来源对部分股价调整不一致。按更正算，每年的超额要变 {0} 个百分点，结论会变成较差的“{1}”。上面的结论不能单独引用。", signed(found.correction), WORSE[found.worse])}</strong></p>
  ) : <p>{t("两个数据来源对部分股价调整不一致。按更正算，每年的超额要变 {0} 个百分点；结论不会因此变差。", signed(found.correction))}</p>;
}

function Judged({ result, question, goal }: { result: Published; question: ResearchQuestion | undefined; goal: number | null }): JSX.Element {
  const { excess, contributions, lessFirstRound } = result;
  // The register is written by hand: while it still says that nothing was tested, its sentence is the old one.
  const behind = question !== undefined && BEFORE_A_RESULT.has(question.status);
  return (
    <>
      {behind ? <p><strong>{t("研究登记还没有更新：下面是已经发布的结果，登记里的状态和说法还是旧的。")}</strong></p> : null}
      <Headline result={result} goal={goal} />
      <PriceSteps found={result.priceSteps} />
      <p><StandingChip result={{ standing: result.standing, standingReasons: result.standingReasons, preregistration: { inconclusive: result.inconclusive } }} />{" "}{(!behind && question?.result) || sentences(result.standingReasons)}</p>
      {!behind && question?.result ? <p>{sentences(result.standingReasons)}</p> : null}
      <p>{t("这些数字的性质：{0}。", trustLabel(result.trustClass))}{" "}{t("没有用真钱。")}</p>
      <Caveats result={result} />
      <h3>{t("比可交易股票的等权组合，每年多多少")}</h3>
      <p>{t("目标按两个年化增长率之差判断。下面用的是登记的算法（{0}），数值不一样，所以条上不画目标。", result.measure ?? t("没有记录"))}</p>
      <GoalInterval excess={excess} goal={null} least={result.least} />
      <p className="atlas-note">{t("{0} 是事先写下的界线：每年多赚不到 {0} 个百分点，就不值得去做。", String(result.least))}</p>
      <Conditions conditions={result.conditions} />
      <p><Link className="ops-link" to={`/backtests?run=${result.backtestId}`}>{tx("在回测页看完整记录 {0}", <ArrowRight size={12} aria-hidden="true" />)}</Link></p>
      <h3>{t("每一部分多带来了多少")}</h3>
      <p>{t("主模型减去去掉这一部分的模型。这五个数只是描述：不改变结论，也不能相加；区间里包含零的，看不出它有没有帮助。")}</p>
      <Intervals label={t("每一部分多带来了多少")} rows={contributions} names={WITHOUT} />
      {lessFirstRound ? <p>{t("比第一轮的模型每年多 {0} 个百分点（95% 区间 {1}）。这个数也不决定任何事。", signed(lessFirstRound.point), between(lessFirstRound))}</p> : null}
      <h3>{t("收益从哪里来")}</h3>
      <WhereFrom found={result.whereFrom} />
      <details><summary>{t("这些数字读自哪个文件")}</summary><small><Path>{result.sourcePath}</Path></small></details>
    </>
  );
}

/** The state of the one real test: not judged yet, judged, or closed without a run. */
export function ModelResultSection(): JSX.Element {
  const answer = useModelResult();
  const register = useRegister();
  const question = register.data?.data.questions?.find(({ id }) => id === MODEL);
  const goal = register.data?.data.goal?.excessPoints ?? null;
  const result = answer.data?.data;
  const status = question?.status;
  return (
    <section className="atlas-surface" aria-labelledby="model-result-title">
      <header className="atlas-surface-header"><h2 id="model-result-title">{t("检验结果")}</h2></header>
      <div className="atlas-surface-body">
        {answer.error ? <StateView state="error" title={t("读不到检验结果")} detail={answer.error.message} />
          : answer.data === undefined || (!result && register.isPending) ? <p>{t("正在读取。")}</p>
            : result?.state === "unreadable" ? <p><strong>{t("发布的结果读不了或被改过，不显示任何数字。")}</strong>{" "}<Path>{result.sourcePath}</Path></p>
              : result ? <Judged result={result} question={question} goal={goal} />
                : !status ? <p><strong>{t("读不到状态，不能说它检验过没有。本页只列输入，不放任何业绩数字。")}</strong></p>
                  : BEFORE_A_RESULT.has(status) ? (
                    <>
                      <p><strong>{t("还没有用任何收益检验过它。本页没有、也不会编出任何业绩数字。")}</strong></p>
                      <p>{NEXT[status]}{status === "running" ? <>{" "}{NOTHING_TO_DO}{" "}{t("本页看不到程序是不是中途停了。")}</> : null}</p>
                      <p>{t("事先的估计（检验前写下）：每年比等权组合多赚 0 到 6 个百分点，大约 3 个，低于你的目标（10 个百分点）；最可能的结论是“无法判定”。")}</p>
                    </>
                  ) : status === "blocked" ? (
                    <>
                      <p><strong>{t("检验没有跑完或没有跑成，没有结论，也没有任何数字。")}</strong></p>
                      {question?.result ? <p>{question.result}</p> : null}
                    </>
                  ) : (
                    <>
                      <p><strong>{t("结论已经定了，数字还没有发布到工作台。")}</strong></p>
                      {question?.result ? <p>{question.result}</p> : null}
                      <p>{t("发布它的命令：")}</p>
                      <Command>python scripts/publish_registered_run.py ALPHA_C37</Command>
                    </>
                  )}
        {register.isPending ? null : (
          <p>
            {t("研究登记（检验前写下问题和标准的清单）里的状态：")}{" "}
            {status ? <span className="atlas-chip" data-tone={QUESTION[status].tone}>{QUESTION[status].label}</span>
              : <span className="atlas-chip" data-tone="neutral">{t("读不到研究登记。")}</span>}
          </p>
        )}
      </div>
    </section>
  );
}
